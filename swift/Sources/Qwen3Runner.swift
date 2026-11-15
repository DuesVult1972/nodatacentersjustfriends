import Foundation
import Metal

/// Executes a contiguous range of complete Qwen3 decoder blocks on the Apple GPU.
///
/// Everything that touches the residual stream stays on the device: input
/// RMSNorm, q/k/v projections, per-head Q/K RMSNorm, RoPE, KV-cache append,
/// causal grouped-query attention, o projection, residual + post-attention
/// norm, SwiGLU projections, the activation, the down projection and the final
/// residual add.
///
/// One command buffer per token, one `waitUntilCompleted` per token: the host
/// writes the input activation and reads the output activation, nothing else.
final class Qwen3Runner {
    /// A projection that may be fp32 or int8 (weight-only quantization).
    struct Weight {
        let rows: Int
        let cols: Int
        let f32: MetalEngine.Matrix?
        let i8: MetalEngine.QuantMatrix?
        var label: String { i8 == nil ? "fp32" : "int8" }
        var bytes: Int { i8?.bytes ?? (rows * cols * MemoryLayout<Float>.stride) }
    }

    struct Layer {
        let q: Weight
        let k: Weight
        let v: Weight
        let o: Weight
        let gate: Weight
        let up: Weight
        let down: Weight
        let inNorm: MTLBuffer
        let postNorm: MTLBuffer
        let qNorm: MTLBuffer
        let kNorm: MTLBuffer
    }

    /// KV cache for one layer: [capacity, kvHeads*headDim] float32 rows.
    final class KVCache {
        var keys: MTLBuffer
        var values: MTLBuffer
        var capacity: Int
        var count = 0
        init(keys: MTLBuffer, values: MTLBuffer, capacity: Int) {
            self.keys = keys
            self.values = values
            self.capacity = capacity
        }
    }

    final class SessionState {
        var kvs: [KVCache]
        init(layerCount: Int) { kvs = [] ; _ = layerCount }
    }

    final class Scratch {
        let x, y, q, k, v, att, o, res, y2, gate, up, w, down: MTLBuffer
        init(engine: MetalEngine, cfg: Qwen3Config) throws {
            func buffer(_ count: Int) throws -> MTLBuffer {
                guard let value = engine.emptyVector(count) else {
                    throw MeshFailure("Metal buffer allocation failed")
                }
                return value
            }
            x = try buffer(cfg.hidden)
            y = try buffer(cfg.hidden)
            q = try buffer(cfg.heads * cfg.headDim)
            k = try buffer(cfg.kvHeads * cfg.headDim)
            v = try buffer(cfg.kvHeads * cfg.headDim)
            att = try buffer(cfg.heads * cfg.headDim)
            o = try buffer(cfg.hidden)
            res = try buffer(cfg.hidden)
            y2 = try buffer(cfg.hidden)
            gate = try buffer(cfg.intermediate)
            up = try buffer(cfg.intermediate)
            w = try buffer(cfg.intermediate)
            down = try buffer(cfg.hidden)
        }
    }

    let cfg: Qwen3Config
    let engine: MetalEngine
    let start: Int
    let end: Int
    let layers: [Layer]
    let maxSessions: Int
    let maxContext: Int
    var sessions: [String: [KVCache]] = [:]
    var layersExecuted = 0        // block invocations
    var layerTokens = 0           // layer x token work units
    var tokensProcessed = 0
    private var scratch: Scratch?
    private let cosTable: MTLBuffer
    private let sinTable: MTLBuffer
    private let kvStride: Int

    let quantized: Bool

    init(modelDirectory: String, start: Int, end: Int, engine: MetalEngine,
         maxSessions: Int = 8, maxContext: Int = 4096, quantize: Bool = false) throws {
        let cfg = try Qwen3Config.load(directory: modelDirectory)
        guard 0 <= start, start < end, end <= cfg.layers else {
            throw MeshFailure("invalid layer range \(start)..<\(end)")
        }
        let path = modelDirectory + "/model.safetensors"
        guard FileManager.default.fileExists(atPath: path) else {
            throw MeshFailure("Swift worker needs a single-file model.safetensors checkpoint")
        }
        let store = try SafeTensors(path: path)
        var loaded: [Layer] = []
        loaded.reserveCapacity(end - start)
        for i in start..<end {
            func weight(_ name: String, _ rows: Int, _ cols: Int) throws -> Weight {
                let values = try store.float32(name)
                guard values.count == rows * cols else {
                    throw MeshFailure("\(name) has \(values.count) values, expected \(rows * cols)")
                }
                if quantize {
                    guard let matrix = engine.quantize(values, rows: rows, cols: cols) else {
                        throw MeshFailure("could not quantize \(name)")
                    }
                    return Weight(rows: rows, cols: cols, f32: nil, i8: matrix)
                }
                guard let matrix = engine.matrix(values, rows: rows, cols: cols) else {
                    throw MeshFailure("could not upload \(name) to the GPU")
                }
                return Weight(rows: rows, cols: cols, f32: matrix, i8: nil)
            }
            func buffer(_ name: String, _ count: Int) throws -> MTLBuffer {
                let values = try store.float32(name)
                guard values.count == count else {
                    throw MeshFailure("\(name) has \(values.count) values, expected \(count)")
                }
                guard let matrix = engine.matrix(values, rows: 1, cols: count) else {
                    throw MeshFailure("could not upload \(name)")
                }
                return matrix.buffer
            }
            let attn = "self_attn."
            let mlp = "mlp."
            let prefix = "model.layers.\(i)."
            loaded.append(Layer(
                q: try weight(prefix + attn + "q_proj.weight", cfg.heads * cfg.headDim, cfg.hidden),
                k: try weight(prefix + attn + "k_proj.weight", cfg.kvHeads * cfg.headDim, cfg.hidden),
                v: try weight(prefix + attn + "v_proj.weight", cfg.kvHeads * cfg.headDim, cfg.hidden),
                o: try weight(prefix + attn + "o_proj.weight", cfg.hidden, cfg.heads * cfg.headDim),
                gate: try weight(prefix + mlp + "gate_proj.weight", cfg.intermediate, cfg.hidden),
                up: try weight(prefix + mlp + "up_proj.weight", cfg.intermediate, cfg.hidden),
                down: try weight(prefix + mlp + "down_proj.weight", cfg.hidden, cfg.intermediate),
                inNorm: try buffer(prefix + "input_layernorm.weight", cfg.hidden),
                postNorm: try buffer(prefix + "post_attention_layernorm.weight", cfg.hidden),
                qNorm: try buffer(prefix + attn + "q_norm.weight", cfg.headDim),
                kNorm: try buffer(prefix + attn + "k_norm.weight", cfg.headDim)))
        }

        // RoPE tables for every position the worker will accept, built once in
        // float32 so the GPU can index them with a buffer offset.
        let dim = cfg.headDim
        let half = dim / 2
        var cosValues = [Float](repeating: 1, count: maxContext * dim)
        var sinValues = [Float](repeating: 0, count: maxContext * dim)
        for position in 0..<maxContext {
            for i in 0..<half {
                let invFreq = 1.0 / pow(cfg.ropeTheta, Double(2 * i) / Double(dim))
                let angle = Double(position) * invFreq
                let c = Float(cos(angle))
                let s = Float(sin(angle))
                let base = position * dim
                cosValues[base + i] = c
                cosValues[base + i + half] = c
                sinValues[base + i] = s
                sinValues[base + i + half] = s
            }
        }
        guard let cosBuffer = engine.matrix(cosValues, rows: maxContext, cols: dim)?.buffer,
              let sinBuffer = engine.matrix(sinValues, rows: maxContext, cols: dim)?.buffer else {
            throw MeshFailure("could not upload RoPE tables")
        }
        self.cfg = cfg
        self.engine = engine
        self.start = start
        self.end = end
        self.layers = loaded
        self.maxSessions = maxSessions
        self.maxContext = maxContext
        self.cosTable = cosBuffer
        self.sinTable = sinBuffer
        self.kvStride = cfg.kvHeads * cfg.headDim
        self.quantized = quantize
    }

    var layerRange: [Int] { [start, end] }

    func reset(_ session: String) { sessions.removeValue(forKey: session) }

    /// Rewinds a session's KV cache to `keep` positions (speculation rollback).
    func truncate(_ session: String, keep: Int) throws {
        guard let caches = sessions[session] else {
            guard keep == 0 else { throw MeshFailure("cannot truncate a session with no cache") }
            return
        }
        let have = caches.first?.count ?? 0
        guard keep >= 0, keep <= have else {
            throw MeshFailure("cannot truncate \(have) positions to \(keep)")
        }
        for cache in caches { cache.count = keep }
    }

    func positions(_ session: String) -> Int { sessions[session]?.first?.count ?? 0 }

    func forward(session: String, startPos: Int, input: [Float], count: Int) throws -> [Float] {
        let hidden = cfg.hidden
        guard input.count == count * hidden else {
            throw MeshFailure("activation must be \(count * hidden) floats, got \(input.count)")
        }
        guard startPos >= 0, startPos + count <= maxContext else {
            throw MeshFailure("position outside context window")
        }
        if sessions[session] == nil {
            guard sessions.count < maxSessions else { throw MeshFailure("session limit reached") }
            sessions[session] = try makeCaches()
        }
        if scratch == nil { scratch = try Scratch(engine: engine, cfg: cfg) }
        var caches = sessions[session]!
        guard caches.first?.count ?? 0 == startPos else {
            throw MeshFailure("KV position mismatch: cache holds \(caches.first?.count ?? 0), got \(startPos)")
        }

        var output = input
        for token in 0..<count {
            let base = token * hidden
            var x = Array(output[base..<(base + hidden)])
            let position = startPos + token
            try ensureCapacity(&caches, need: position + 1)
            x = try runToken(x: x, position: position, caches: &caches)
            output.replaceSubrange(base..<(base + hidden), with: x)
        }
        for cache in caches { cache.count = startPos + count }
        sessions[session] = caches
        layersExecuted += layers.count * count
        layerTokens += layers.count * count
        tokensProcessed += count
        return output
    }

    // MARK: - execution

    private func runToken(x: [Float], position: Int, caches: inout [KVCache]) throws -> [Float] {
        guard let scratch else { throw MeshFailure("scratch buffers missing") }
        engine.write(x, into: scratch.x)
        guard let command = engine.makeCommandBuffer() else { throw MeshFailure("no command buffer") }
        let rowBytes = kvStride * MemoryLayout<Float>.stride
        let tableOffset = position * cfg.headDim * MemoryLayout<Float>.stride

        for index in layers.indices {
            let layer = layers[index]
            let cache = caches[index]

            engine.encodeNorm(x: scratch.x, weight: layer.inNorm, out: scratch.y,
                              cols: cfg.hidden, eps: cfg.eps, command)
            encode(layer.q, x: scratch.y, y: scratch.q, command)
            encode(layer.k, x: scratch.y, y: scratch.k, command)
            encode(layer.v, x: scratch.y, y: scratch.v, command)
            engine.encodeQkNormRope(x: scratch.q, weight: layer.qNorm,
                                    cos: cosTable, sin: sinTable,
                                    cosOffset: tableOffset, sinOffset: tableOffset,
                                    headCount: cfg.heads, headDim: cfg.headDim,
                                    eps: cfg.eps, command)
            engine.encodeQkNormRope(x: scratch.k, weight: layer.kNorm,
                                    cos: cosTable, sin: sinTable,
                                    cosOffset: tableOffset, sinOffset: tableOffset,
                                    headCount: cfg.kvHeads, headDim: cfg.headDim,
                                    eps: cfg.eps, command)
            // Append this token's K/V to the session cache for this layer.
            engine.encodeCopy(from: scratch.k, sourceOffset: 0, to: cache.keys,
                              targetOffset: position * rowBytes, count: kvStride, command)
            engine.encodeCopy(from: scratch.v, sourceOffset: 0, to: cache.values,
                              targetOffset: position * rowBytes, count: kvStride, command)

            engine.encodeAttention(q: scratch.q, keys: cache.keys, values: cache.values,
                                   out: scratch.att, heads: cfg.heads, kvHeads: cfg.kvHeads,
                                   headDim: cfg.headDim, positions: position + 1, command)
            encode(layer.o, x: scratch.att, y: scratch.o, command)
            engine.encodeAddNorm(delta: scratch.o, x: scratch.x, weight: layer.postNorm,
                                 res: scratch.res, out: scratch.y2, cols: cfg.hidden,
                                 eps: cfg.eps, command)
            encode(layer.gate, x: scratch.y2, y: scratch.gate, command)
            encode(layer.up, x: scratch.y2, y: scratch.up, command)
            engine.encodeSwiglu(gate: scratch.gate, up: scratch.up, out: scratch.w,
                                count: cfg.intermediate, command)
            encode(layer.down, x: scratch.w, y: scratch.down, command)
            engine.encodeAdd(scratch.res, scratch.down, out: scratch.x, count: cfg.hidden, command)
        }

        guard engine.commitAndWait(command) else { throw MeshFailure("metal command failed") }
        return engine.read(scratch.x, count: cfg.hidden)
    }

    private func encode(_ weight: Weight, x: MTLBuffer, y: MTLBuffer,
                        _ command: MTLCommandBuffer) {
        if let quantized = weight.i8 {
            engine.encodeMatvec(quantized, x: x, y: y, command)
        } else if let dense = weight.f32 {
            engine.encodeMatvec(dense, x: x, y: y, command)
        }
    }

    // MARK: - KV cache growth

    private func makeCaches(capacity: Int = 128) throws -> [KVCache] {
        var caches: [KVCache] = []
        for _ in layers.indices {
            guard let keys = engine.emptyVector(capacity * kvStride),
                  let values = engine.emptyVector(capacity * kvStride) else {
                throw MeshFailure("could not allocate KV cache")
            }
            caches.append(KVCache(keys: keys, values: values, capacity: capacity))
        }
        return caches
    }

    private func ensureCapacity(_ caches: inout [KVCache], need: Int) throws {
        guard let first = caches.first, need > first.capacity else { return }
        var capacity = first.capacity
        while capacity < need { capacity *= 2 }
        capacity = min(capacity, maxContext)
        for index in caches.indices {
            let old = caches[index]
            guard let keys = engine.emptyVector(capacity * kvStride),
                  let values = engine.emptyVector(capacity * kvStride),
                  let command = engine.makeCommandBuffer() else {
                throw MeshFailure("could not grow KV cache")
            }
            let used = old.count
            if used > 0 {
                engine.encodeCopy(from: old.keys, sourceOffset: 0, to: keys,
                                  targetOffset: 0, count: used * kvStride, command)
                engine.encodeCopy(from: old.values, sourceOffset: 0, to: values,
                                  targetOffset: 0, count: used * kvStride, command)
            }
            guard engine.commitAndWait(command) else { throw MeshFailure("KV grow copy failed") }
            caches[index] = KVCache(keys: keys, values: values, capacity: capacity)
            caches[index].count = used
        }
    }

    func stats() -> [String: Any] {
        [
            "layers": [start, end],
            "layer_count": end - start,
            "device": "apple-metal",
            "torch_device": "metal",
            "dtype": "float32",
            "weights": quantized ? "int8-rowwise" : "fp32",
            "layers_executed": layersExecuted,
            "layer_tokens": layerTokens,
            "tokens_processed": tokensProcessed,
            "active_sessions": sessions.count,
            "max_context": maxContext,
            "max_sessions": maxSessions,
            "gpu": engine.name
        ]
    }
}
