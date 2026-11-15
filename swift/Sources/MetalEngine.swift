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

    /// Row-wise symmetric int8 weights plus one float scale per output row.
    struct QuantMatrix {
        let buffer: MTLBuffer
        let scales: MTLBuffer
        let rows: Int
        let cols: Int
        var bytes: Int { rows * cols }
    }

    let device: MTLDevice
    let queue: MTLCommandQueue
    private let matvecPipeline: MTLComputePipelineState
    private let normPipeline: MTLComputePipelineState
    private let addNormPipeline: MTLComputePipelineState
    private let swigluPipeline: MTLComputePipelineState
    private let qkNormRopePipeline: MTLComputePipelineState
    private let attentionPipeline: MTLComputePipelineState
    private let addPipeline: MTLComputePipelineState
    private let matvecI8Pipeline: MTLComputePipelineState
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



    // Weight-only int8 matvec: y[row] = scales[row] * sum_c q[row*cols+c] * x[c]
    kernel void qwen_matvec_i8(device const char *w [[buffer(0)]],
                               device const float *scales [[buffer(1)]],
                               device const float *x [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               constant uint &cols [[buffer(4)]],
                               constant uint &rows [[buffer(5)]],
                               constant uint &rowsPerGroup [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
        uint row = group * rowsPerGroup + sg;
        if (row >= rows) return;
        device const char *rowp = w + (ulong)row * cols;
        float acc = 0.0f;
        for (uint i = lane; i < cols; i += 32u) {
            acc += float(rowp[i]) * x[i];
        }
        float total = simd_sum(acc);
        if (lane == 0) y[row] = total * scales[row];
    }

    // Per-head RMSNorm + RoPE, in place. One threadgroup per head.
    kernel void qwen_qk_norm_rope(device float *x [[buffer(0)]],
                                  device const float *w [[buffer(1)]],
                                  device const float *cosT [[buffer(2)]],
                                  device const float *sinT [[buffer(3)]],
                                  constant uint &headDim [[buffer(4)]],
                                  constant float &eps [[buffer(5)]],
                                  uint head [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint tcount [[threads_per_threadgroup]]) {
        threadgroup float shared[256];
        threadgroup float partial[32];
        uint base = head * headDim;
        float v = (tid < headDim) ? x[base + tid] : 0.0f;
        float sq = simd_sum(v * v);
        if (lane == 0) partial[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            uint groups = (tcount + 31u) / 32u;
            for (uint g = 0; g < groups; ++g) total += partial[g];
            partial[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = rsqrt(partial[0] / float(headDim) + eps);
        if (tid < headDim) shared[tid] = v * scale * w[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint halfDim = headDim / 2u;
        if (tid < halfDim) {
            float a = shared[tid];
            float b = shared[tid + halfDim];
            x[base + tid] = a * cosT[tid] - b * sinT[tid];
            x[base + tid + halfDim] = b * cosT[tid + halfDim] + a * sinT[tid + halfDim];
        }
    }

    // Causal grouped-query attention for a single token against a KV cache.
    kernel void qwen_attention(device const float *q [[buffer(0)]],
                               device const float *kcache [[buffer(1)]],
                               device const float *vcache [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               constant uint &heads [[buffer(4)]],
                               constant uint &kvHeads [[buffer(5)]],
                               constant uint &headDim [[buffer(6)]],
                               constant uint &positions [[buffer(7)]],
                               constant uint &kvStride [[buffer(8)]],
                               uint head [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint tcount [[threads_per_threadgroup]]) {
        threadgroup float scores[4096];
        threadgroup float partial[32];
        uint group = heads / kvHeads;
        uint kv = head / group;
        uint qBase = head * headDim;
        uint kBase = kv * headDim;
        float scale = rsqrt(float(headDim));
        uint groups = (tcount + 31u) / 32u;

        float localMax = -INFINITY;
        for (uint t = tid; t < positions; t += tcount) {
            device const float *row = kcache + (ulong)t * kvStride + kBase;
            float dot = 0.0f;
            for (uint d = 0; d < headDim; ++d) dot += q[qBase + d] * row[d];
            float s = dot * scale;
            scores[t] = s;
            localMax = max(localMax, s);
        }
        float gm = simd_max(localMax);
        if (lane == 0) partial[sg] = gm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float m = partial[0];
            for (uint g = 1; g < groups; ++g) m = max(m, partial[g]);
            partial[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = partial[0];

        float localSum = 0.0f;
        for (uint t = tid; t < positions; t += tcount) {
            float e = exp(scores[t] - m);
            scores[t] = e;
            localSum += e;
        }
        float gs = simd_sum(localSum);
        if (lane == 0) partial[sg] = gs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint g = 0; g < groups; ++g) total += partial[g];
            partial[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = 1.0f / partial[0];

        if (tid < headDim) {
            float acc = 0.0f;
            for (uint t = 0; t < positions; ++t) {
                acc += scores[t] * inv * vcache[(ulong)t * kvStride + kBase + tid];
            }
            out[qBase + tid] = acc;
        }
    }

    // Elementwise add (residual + mlp output)
    kernel void qwen_add(device const float *a [[buffer(0)]],
                         device const float *b [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint &n [[buffer(3)]],
                         uint id [[thread_position_in_grid]]) {
        if (id < n) out[id] = a[id] + b[id];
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
        let compiled: MTLLibrary
        do {
            compiled = try device.makeLibrary(source: Self.source, options: nil)
        } catch {
            FileHandle.standardError.write("Metal library compile failed: \(error)\n"
                .data(using: .utf8)!)
            return nil
        }
        let library = compiled
        guard true,
              let matvecFn = library.makeFunction(name: "qwen_matvec"),
              let normFn = library.makeFunction(name: "qwen_rmsnorm"),
              let addNormFn = library.makeFunction(name: "qwen_addnorm"),
              let swigluFn = library.makeFunction(name: "qwen_swiglu"),
              let matvec = try? device.makeComputePipelineState(function: matvecFn),
              let norm = try? device.makeComputePipelineState(function: normFn),
              let addNorm = try? device.makeComputePipelineState(function: addNormFn),
              let swiglu = try? device.makeComputePipelineState(function: swigluFn),
              let qkFn = library.makeFunction(name: "qwen_qk_norm_rope"),
              let attnFn = library.makeFunction(name: "qwen_attention"),
              let addFn = library.makeFunction(name: "qwen_add"),
              let i8Fn = library.makeFunction(name: "qwen_matvec_i8"),
              let qk = try? device.makeComputePipelineState(function: qkFn),
              let attn = try? device.makeComputePipelineState(function: attnFn),
              let add = try? device.makeComputePipelineState(function: addFn),
              let i8 = try? device.makeComputePipelineState(function: i8Fn) else {
            return nil
        }
        self.device = device
        self.queue = queue
        self.matvecPipeline = matvec
        self.normPipeline = norm
        self.addNormPipeline = addNorm
        self.swigluPipeline = swiglu
        self.qkNormRopePipeline = qk
        self.attentionPipeline = attn
        self.addPipeline = add
        self.matvecI8Pipeline = i8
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


    /// Per-head RMSNorm + RoPE in place over `headCount * headDim` floats.
    func encodeQkNormRope(x: MTLBuffer, weight: MTLBuffer, cos: MTLBuffer, sin: MTLBuffer,
                          cosOffset: Int = 0, sinOffset: Int = 0,
                          headCount: Int, headDim: Int, eps: Float,
                          _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(qkNormRopePipeline)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(weight, offset: 0, index: 1)
        encoder.setBuffer(cos, offset: cosOffset, index: 2)
        encoder.setBuffer(sin, offset: sinOffset, index: 3)
        var dim = UInt32(headDim)
        var epsilon = eps
        encoder.setBytes(&dim, length: 4, index: 4)
        encoder.setBytes(&epsilon, length: 4, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: headCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeAttention(q: MTLBuffer, keys: MTLBuffer, values: MTLBuffer, out: MTLBuffer,
                         heads: Int, kvHeads: Int, headDim: Int, positions: Int,
                         _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(attentionPipeline)
        encoder.setBuffer(q, offset: 0, index: 0)
        encoder.setBuffer(keys, offset: 0, index: 1)
        encoder.setBuffer(values, offset: 0, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        var h = UInt32(heads)
        var kv = UInt32(kvHeads)
        var dim = UInt32(headDim)
        var pos = UInt32(positions)
        var stride = UInt32(kvHeads * headDim)
        encoder.setBytes(&h, length: 4, index: 4)
        encoder.setBytes(&kv, length: 4, index: 5)
        encoder.setBytes(&dim, length: 4, index: 6)
        encoder.setBytes(&pos, length: 4, index: 7)
        encoder.setBytes(&stride, length: 4, index: 8)
        encoder.dispatchThreadgroups(MTLSize(width: heads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func encodeAdd(_ a: MTLBuffer, _ b: MTLBuffer, out: MTLBuffer, count: Int,
                   _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(addPipeline)
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        var n = UInt32(count)
        encoder.setBytes(&n, length: 4, index: 3)
        let groups = (count + 255) / 256
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Copies `count` floats between buffers inside one command buffer.
    func encodeCopy(from source: MTLBuffer, sourceOffset: Int, to target: MTLBuffer,
                    targetOffset: Int, count: Int, _ command: MTLCommandBuffer) {
        guard let blit = command.makeBlitCommandEncoder() else { return }
        blit.copy(from: source, sourceOffset: sourceOffset, to: target,
                  destinationOffset: targetOffset, size: count * MemoryLayout<Float>.stride)
        blit.endEncoding()
    }


    /// Quantizes row-major float32 weights to int8 with per-row scales.
    func quantize(_ values: [Float], rows: Int, cols: Int) -> QuantMatrix? {
        guard values.count == rows * cols, rows > 0, cols > 0 else { return nil }
        var quantized = [Int8](repeating: 0, count: rows * cols)
        var scales = [Float](repeating: 1, count: rows)
        values.withUnsafeBufferPointer { source in
            for row in 0..<rows {
                let base = row * cols
                var peak: Float = 0
                for c in 0..<cols { peak = max(peak, abs(source[base + c])) }
                let scale = peak > 0 ? peak / 127.0 : 1.0
                scales[row] = scale
                let inverse = 1.0 / scale
                for c in 0..<cols {
                    let scaled = (source[base + c] * inverse).rounded()
                    quantized[base + c] = Int8(max(-127, min(127, scaled)))
                }
            }
        }
        guard let buffer = device.makeBuffer(bytes: quantized,
                                             length: rows * cols * MemoryLayout<Int8>.stride,
                                             options: .storageModeShared),
              let scaleBuffer = device.makeBuffer(bytes: scales,
                                                  length: rows * MemoryLayout<Float>.stride,
                                                  options: .storageModeShared) else { return nil }
        return QuantMatrix(buffer: buffer, scales: scaleBuffer, rows: rows, cols: cols)
    }

    func encodeMatvec(_ w: QuantMatrix, x: MTLBuffer, y: MTLBuffer,
                      _ command: MTLCommandBuffer) {
        guard let encoder = command.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(matvecI8Pipeline)
        encoder.setBuffer(w.buffer, offset: 0, index: 0)
        encoder.setBuffer(w.scales, offset: 0, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(y, offset: 0, index: 3)
        var cols = UInt32(w.cols)
        var rows = UInt32(w.rows)
        var perGroup = UInt32(rowsPerGroup)
        encoder.setBytes(&cols, length: 4, index: 4)
        encoder.setBytes(&rows, length: 4, index: 5)
        encoder.setBytes(&perGroup, length: 4, index: 6)
        let groups = (w.rows + rowsPerGroup - 1) / rowsPerGroup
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
