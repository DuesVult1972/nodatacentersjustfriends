import Foundation
import Metal
import MetalPerformanceShaders

/// Metal compute for the two heavy per-token operations in a decoder block:
/// the projection mat-vectors and the RMSNorm reduction.
///
/// The kernels are compiled from source at runtime so the same code runs on
/// macOS and iOS without a .metallib build step (no Xcode required).
final class MetalEngine {
    struct Matrix {
        let buffer: MTLBuffer
        let rows: Int
        let cols: Int
    }

    let device: MTLDevice
    let queue: MTLCommandQueue
    private let matvecPipeline: MTLComputePipelineState
    private let normPipeline: MTLComputePipelineState
    private let addNormPipeline: MTLComputePipelineState
    private let swigluPipeline: MTLComputePipelineState
    private let simdWidth: Int
    private let rowsPerGroup: Int

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    // y[row] = sum_i w[row*cols + i] * x[i]
    // One simdgroup per output row, ROWS_PER_GROUP rows per threadgroup.
    kernel void qwen_matvec(device const float *w [[buffer(0)]],
                            device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint &cols [[buffer(3)]],
                            constant uint &rows [[buffer(4)]],
                            constant uint &rowsPerGroup [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
        uint row = group * rowsPerGroup + sg;
        if (row >= rows) return;
        device const float *rowp = w + (ulong)row * cols;
        float acc = 0.0f;
        for (uint i = lane; i < cols; i += 32u) {
            acc += rowp[i] * x[i];
        }
        float total = simd_sum(acc);
        if (lane == 0) y[row] = total;
    }

    // out = x * rsqrt(mean(x^2) + eps) * weight, one threadgroup per row.
    kernel void qwen_rmsnorm(device const float *x [[buffer(0)]],
                             device const float *w [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             constant uint &cols [[buffer(3)]],
                             constant float &eps [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint tcount [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
        threadgroup float partial[32];
        device const float *rowp = x + (ulong)row * cols;
        float sum = 0.0f;
        for (uint i = tid; i < cols; i += tcount) {
            float v = rowp[i];
            sum += v * v;
        }
        float groupSum = simd_sum(sum);
        if (lane == 0) partial[sg] = groupSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint groups = (tcount + 31u) / 32u;
        float total = (tid == 0) ? partial[0] : 0.0f;
        if (tid == 0) {
            for (uint g = 1; g < groups; ++g) total += partial[g];
            partial[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = rsqrt(partial[0] / float(cols) + eps);
        for (uint i = tid; i < cols; i += tcount) {
            out[(ulong)row * cols + i] = rowp[i] * scale * w[i];
        }
    }

    // res = x + delta; out = normalized(res) * weight
    kernel void qwen_addnorm(device const float *delta [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device const float *w [[buffer(2)]],
                             device float *res [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant uint &cols [[buffer(5)]],
                             constant float &eps [[buffer(6)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint tcount [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
        threadgroup float partial[32];
        float sum = 0.0f;
        for (uint i = tid; i < cols; i += tcount) {
            float v = x[i] + delta[i];
            res[i] = v;
            sum += v * v;
        }
        float groupSum = simd_sum(sum);
        if (lane == 0) partial[sg] = groupSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint groups = (tcount + 31u) / 32u;
        if (tid == 0) {
            float total = partial[0];
            for (uint g = 1; g < groups; ++g) total += partial[g];
            partial[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = rsqrt(partial[0] / float(cols) + eps);
        for (uint i = tid; i < cols; i += tcount) {
            out[i] = res[i] * scale * w[i];
        }
    }

    // SwiGLU: out = silu(gate) * up
    kernel void qwen_swiglu(device const float *gate [[buffer(0)]],
                            device const float *up [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant uint &n [[buffer(3)]],
                            uint id [[thread_position_in_grid]]) {
        if (id >= n) return;
        float g = gate[id];
        out[id] = (g / (1.0f + exp(-g))) * up[id];
    }
    """

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        guard let library = try? device.makeLibrary(source: Self.source, options: nil),
              let matvecFn = library.makeFunction(name: "qwen_matvec"),
              let normFn = library.makeFunction(name: "qwen_rmsnorm"),
              let addNormFn = library.makeFunction(name: "qwen_addnorm"),
              let swigluFn = library.makeFunction(name: "qwen_swiglu"),
              let matvec = try? device.makeComputePipelineState(function: matvecFn),
              let norm = try? device.makeComputePipelineState(function: normFn),
              let addNorm = try? device.makeComputePipelineState(function: addNormFn),
              let swiglu = try? device.makeComputePipelineState(function: swigluFn) else {
            return nil
        }
        self.device = device
        self.queue = queue
        self.matvecPipeline = matvec
        self.normPipeline = norm
        self.addNormPipeline = addNorm
        self.swigluPipeline = swiglu
        self.simdWidth = matvec.threadExecutionWidth
        self.rowsPerGroup = max(1, 256 / max(1, matvec.threadExecutionWidth))
    }

    var name: String { device.name }

    func matrix(_ values: [Float], rows: Int, cols: Int) -> Matrix? {
        guard values.count == rows * cols, rows > 0, cols > 0 else { return nil }
        let bytes = values.count * MemoryLayout<Float>.stride
        guard let buffer = device.makeBuffer(bytes: values, length: bytes,
                                             options: .storageModeShared) else { return nil }
        return Matrix(buffer: buffer, rows: rows, cols: cols)
    }

    func emptyVector(_ count: Int) -> MTLBuffer? {
        device.makeBuffer(length: max(4, count * MemoryLayout<Float>.stride),
                          options: .storageModeShared)
    }

    func makeCommandBuffer() -> MTLCommandBuffer? { queue.makeCommandBuffer() }

    /// Encodes y = W x into an existing command buffer.
    func encodeMatvec(_ w: Matrix, x: MTLBuffer, y: MTLBuffer,
                      _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(matvecPipeline)
        encoder.setBuffer(w.buffer, offset: 0, index: 0)
        encoder.setBuffer(x, offset: 0, index: 1)
        encoder.setBuffer(y, offset: 0, index: 2)
        var cols = UInt32(w.cols)
        var rows = UInt32(w.rows)
        var perGroup = UInt32(rowsPerGroup)
        encoder.setBytes(&cols, length: 4, index: 3)
        encoder.setBytes(&rows, length: 4, index: 4)
        encoder.setBytes(&perGroup, length: 4, index: 5)
        let groups = (w.rows + rowsPerGroup - 1) / rowsPerGroup
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeNorm(x: MTLBuffer, weight: MTLBuffer, out: MTLBuffer,
                    cols: Int, eps: Float, _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(normPipeline)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(weight, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        var columns = UInt32(cols)
        var epsilon = eps
        encoder.setBytes(&columns, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }


    /// res = x + delta; out = rmsnorm(res) * weight — encoded into `command`.
    func encodeAddNorm(delta: MTLBuffer, x: MTLBuffer, weight: MTLBuffer,
                       res: MTLBuffer, out: MTLBuffer, cols: Int, eps: Float,
                       _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(addNormPipeline)
        encoder.setBuffer(delta, offset: 0, index: 0)
        encoder.setBuffer(x, offset: 0, index: 1)
        encoder.setBuffer(weight, offset: 0, index: 2)
        encoder.setBuffer(res, offset: 0, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        var columns = UInt32(cols)
        var epsilon = eps
        encoder.setBytes(&columns, length: 4, index: 5)
        encoder.setBytes(&epsilon, length: 4, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeSwiglu(gate: MTLBuffer, up: MTLBuffer, out: MTLBuffer, count: Int,
                      _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(swigluPipeline)
        encoder.setBuffer(gate, offset: 0, index: 0)
        encoder.setBuffer(up, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        var n = UInt32(count)
        encoder.setBytes(&n, length: 4, index: 3)
        let groups = (count + 255) / 256
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Runs queued work and blocks until the GPU is finished.
    @discardableResult
    func commitAndWait(_ command: MTLCommandBuffer) -> Bool {
        command.commit()
        command.waitUntilCompleted()
        return command.status == .completed
    }

    func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    func write(_ values: [Float], into buffer: MTLBuffer) {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: values.count)
        values.withUnsafeBufferPointer { source in
            pointer.update(from: source.baseAddress!, count: values.count)
        }
    }
}
