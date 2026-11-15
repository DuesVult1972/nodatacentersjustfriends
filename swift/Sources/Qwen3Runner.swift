import Foundation
import Metal

/// Holds a contiguous range of complete Qwen3 decoder blocks and executes them
/// on the Apple GPU.
///
/// Per decoder block the GPU runs: input RMSNorm, q/k/v projections, o
/// projection + residual + post-attention RMSNorm, both SwiGLU projections,
/// the SwiGLU activation and the down projection. Only per-head Q/K norm, RoPE,
/// causal attention and softmax run on the CPU (real float32 math on real weights).
///
/// Two command-buffer waits per block: one after q/k/v (the host needs them for
/// attention), one after the whole MLP chain.
final class Qwen3Runner {
    struct Layer {
        let q: MetalEngine.Matrix
        let k: MetalEngine.Matrix
        let v: MetalEngine.Matrix
        let o: MetalEngine.Matrix
        let gate: MetalEngine.Matrix
        let up: MetalEngine.Matrix
        let down: MetalEngine.Matrix
        let qNorm: [Float]
        let kNorm: [Float]
        let inNormBuffer: MTLBuffer
        let postNormBuffer: MTLBuffer
    }

    final class SessionState {
        var keys: [[Float]] = []
        var values: [[Float]] = []
    }

    /// Reused across tokens and layers; allocated once.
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
    var sessions: [String: [SessionState]] = [:]
    var layersExecuted = 0   // block invocations
    var layerTokens = 0      // layer x token work units
    var tokensProcessed = 0
    private var scratch: Scratch?

    init(modelDirectory: String, start: Int, end: Int, engine: MetalEngine,
         maxSessions: Int = 8, maxContext: Int = 4096) throws {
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
            func weight(_ name: String, _ rows: Int, _ cols: Int) throws -> MetalEngine.Matrix {
                let values = try store.float32(name)
                guard values.count == rows * cols else {
                    throw MeshFailure("\(name) has \(values.count) values, expected \(rows * cols)")
                }
                guard let matrix = engine.matrix(values, rows: rows, cols: cols) else {
                    throw MeshFailure("could not upload \(name) to the GPU")
                }
                return matrix
            }
            func normBuffer(_ name: String, _ count: Int) throws -> MTLBuffer {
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
                qNorm: try store.float32(prefix + attn + "q_norm.weight"),
                kNorm: try store.float32(prefix + attn + "k_norm.weight"),
                inNormBuffer: try normBuffer(prefix + "input_layernorm.weight", cfg.hidden),
                postNormBuffer: try normBuffer(prefix + "post_attention_layernorm.weight", cfg.hidden)))
        }
        self.cfg = cfg
        self.engine = engine
        self.start = start
        self.end = end
        self.layers = loaded
        self.maxSessions = maxSessions
        self.maxContext = maxContext
    }

    var layerRange: [Int] { [start, end] }

    func reset(_ session: String) { sessions.removeValue(forKey: session) }

    func positions(_ session: String) -> Int { sessions[session]?.first?.keys.count ?? 0 }

    /// Executes all layers for `count` consecutive tokens beginning at `startPos`.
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
            sessions[session] = (0..<layers.count).map { _ in SessionState() }
        }
        if scratch == nil { scratch = try Scratch(engine: engine, cfg: cfg) }
        var state = sessions[session]!
        guard state.first?.keys.count ?? 0 == startPos else {
            throw MeshFailure("KV position mismatch: cache holds \(state.first?.keys.count ?? 0), got \(startPos)")
        }

        var output = input
        for token in 0..<count {
            let base = token * hidden
            var x = Array(output[base..<(base + hidden)])
            for index in layers.indices {
                x = try run(layer: layers[index], state: &state[index],
                            position: startPos + token, x: x)
            }
            output.replaceSubrange(base..<(base + hidden), with: x)
        }
        sessions[session] = state
        for _ in layers { layersExecuted += 1 }
        for _ in 0..<count { layerTokens += layers.count }
        tokensProcessed += count
        return output
    }

    // MARK: - block math

    private func run(layer: Layer, state: inout SessionState, position: Int,
                     x: [Float]) throws -> [Float] {
        let hidden = cfg.hidden
        let heads = cfg.heads
        let kvHeads = cfg.kvHeads
        let headDim = cfg.headDim
        let group = cfg.group
        guard let scratch else { throw MeshFailure("scratch buffers missing") }

        engine.write(x, into: scratch.x)

        // Command 1: input norm + q/k/v projections.
        guard let command1 = engine.makeCommandBuffer() else { throw MeshFailure("no command buffer") }
        engine.encodeNorm(x: scratch.x, weight: layer.inNormBuffer, out: scratch.y,
                          cols: hidden, eps: cfg.eps, command1)
        engine.encodeMatvec(layer.q, x: scratch.y, y: scratch.q, command1)
        engine.encodeMatvec(layer.k, x: scratch.y, y: scratch.k, command1)
        engine.encodeMatvec(layer.v, x: scratch.y, y: scratch.v, command1)
        guard engine.commitAndWait(command1) else { throw MeshFailure("metal command failed (qkv)") }

        var q = engine.read(scratch.q, count: heads * headDim)
        var k = engine.read(scratch.k, count: kvHeads * headDim)
        let v = engine.read(scratch.v, count: kvHeads * headDim)

        // Per-head Q/K RMSNorm and RoPE (float32, HF rotate_half convention).
        let (cosTable, sinTable) = ropeTables(position)
        for head in 0..<heads {
            let offset = head * headDim
            rmsNormInPlace(&q, offset: offset, length: headDim, weight: layer.qNorm)
            applyRoPE(&q, offset: offset, length: headDim, cos: cosTable, sin: sinTable)
        }
        for head in 0..<kvHeads {
            let offset = head * headDim
            rmsNormInPlace(&k, offset: offset, length: headDim, weight: layer.kNorm)
            applyRoPE(&k, offset: offset, length: headDim, cos: cosTable, sin: sinTable)
        }
        state.keys.append(k)
        state.values.append(v)

        // Causal grouped-query attention against the session KV cache.
        var attention = [Float](repeating: 0, count: heads * headDim)
        let scale = 1.0 / Float(Double(headDim).squareRoot())
        var scores = [Float](repeating: 0, count: state.keys.count)
        for head in 0..<heads {
            let kvHead = head / group
            let qBase = head * headDim
            let keyBase = kvHead * headDim
            var maxScore = -Float.greatestFiniteMagnitude
            for t in state.keys.indices {
                var dot: Float = 0
                let keys = state.keys[t]
                for d in 0..<headDim { dot += q[qBase + d] * keys[keyBase + d] }
                let score = dot * scale
                scores[t] = score
                if score > maxScore { maxScore = score }
            }
            var total: Float = 0
            for t in scores.indices {
                let value = expf(scores[t] - maxScore)
                scores[t] = value
                total += value
            }
            let inv = 1 / total
            let outBase = head * headDim
            for t in scores.indices {
                let weight = scores[t] * inv
                let values = state.values[t]
                for d in 0..<headDim {
                    attention[outBase + d] += weight * values[keyBase + d]
                }
            }
        }
        engine.write(attention, into: scratch.att)

        // Command 2: o_proj, residual, post norm, full SwiGLU MLP — one sync.
        guard let command2 = engine.makeCommandBuffer() else { throw MeshFailure("no command buffer") }
        engine.encodeMatvec(layer.o, x: scratch.att, y: scratch.o, command2)
        engine.encodeAddNorm(delta: scratch.o, x: scratch.x, weight: layer.postNormBuffer,
                             res: scratch.res, out: scratch.y2, cols: hidden,
                             eps: cfg.eps, command2)
        engine.encodeMatvec(layer.gate, x: scratch.y2, y: scratch.gate, command2)
        engine.encodeMatvec(layer.up, x: scratch.y2, y: scratch.up, command2)
        engine.encodeSwiglu(gate: scratch.gate, up: scratch.up, out: scratch.w,
                            count: cfg.intermediate, command2)
        engine.encodeMatvec(layer.down, x: scratch.w, y: scratch.down, command2)
        guard engine.commitAndWait(command2) else { throw MeshFailure("metal command failed (mlp)") }

        let residual = engine.read(scratch.res, count: hidden)
        let fed = engine.read(scratch.down, count: hidden)
        var result = [Float](repeating: 0, count: hidden)
        for i in 0..<hidden { result[i] = residual[i] + fed[i] }
        return result
    }

    private func ropeTables(_ position: Int) -> ([Float], [Float]) {
        let dim = cfg.headDim
        let half = dim / 2
        var cosTable = [Float](repeating: 1, count: dim)
        var sinTable = [Float](repeating: 0, count: dim)
        for i in 0..<half {
            let invFreq = 1.0 / pow(cfg.ropeTheta, Double(2 * i) / Double(dim))
            let angle = Double(position) * invFreq
            let c = Float(cos(angle))
            let s = Float(sin(angle))
            cosTable[i] = c
            cosTable[i + half] = c
            sinTable[i] = s
            sinTable[i + half] = s
        }
        return (cosTable, sinTable)
    }

    private func applyRoPE(_ vector: inout [Float], offset: Int, length: Int,
                           cos: [Float], sin: [Float]) {
        let half = length / 2
        var original = [Float](repeating: 0, count: half)
        for i in 0..<half { original[i] = vector[offset + i] }
        var upper = [Float](repeating: 0, count: half)
        for i in 0..<half { upper[i] = vector[offset + half + i] }
        for i in 0..<half {
            vector[offset + i] = original[i] * cos[i] - upper[i] * sin[i]
            vector[offset + half + i] = upper[i] * cos[i + half] + original[i] * sin[i + half]
        }
    }

    private func rmsNormInPlace(_ vector: inout [Float], offset: Int, length: Int,
                                weight: [Float]) {
        var sum: Float = 0
        for i in 0..<length {
            let value = vector[offset + i]
            sum += value * value
        }
        let scale = 1.0 / sqrtf(sum / Float(length) + cfg.eps)
        for i in 0..<length {
            vector[offset + i] = vector[offset + i] * scale * weight[i]
        }
    }

    func stats() -> [String: Any] {
        [
            "layers": [start, end],
            "layer_count": end - start,
            "device": "apple-metal",
            "torch_device": "metal",
            "dtype": "float32",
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
