import Foundation

/// Minimal safetensors reader: parses the JSON header and converts tensors to
/// Float32. Supports F32, BF16 and F16 storage (Qwen3 ships BF16).
struct SafeTensors {
    struct Entry {
        let dtype: String
        let shape: [Int]
        let begin: Int      // byte offset inside the data section
        let end: Int
        var count: Int { shape.reduce(1, *) }
    }

    private let data: Data
    private(set) var entries: [String: Entry] = [:]

    init(path: String) throws {
        let url = URL(fileURLWithPath: path)
        data = try Data(contentsOf: url, options: [.mappedIfSafe])
        guard data.count > 8 else { throw MeshFailure("safetensors file too small") }
        // The length prefix is a little-endian UInt64 (unlike the big-endian
        // frame headers used by the mesh protocol).
        var headerLength = 0
        data.withUnsafeBytes { raw in
            var value: UInt64 = 0
            memcpy(&value, raw.baseAddress!, 8)
            headerLength = Int(UInt64(littleEndian: value))
        }
        let headerStart = 8
        guard headerStart + headerLength <= data.count else {
            throw MeshFailure("safetensors header length exceeds file size")
        }
        let headerData = data.subdata(in: headerStart..<(headerStart + headerLength))
        guard let raw = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw MeshFailure("invalid safetensors header")
        }
        let base = headerStart + headerLength
        for (name, value) in raw where name != "__metadata__" {
            guard let info = value as? [String: Any],
                  let dtype = info["dtype"] as? String,
                  let shape = info["shape"] as? [Int],
                  let offsets = info["data_offsets"] as? [Int], offsets.count == 2 else {
                throw MeshFailure("invalid tensor entry \(name)")
            }
            entries[name] = Entry(dtype: dtype, shape: shape,
                                  begin: base + offsets[0], end: base + offsets[1])
        }
    }

    func entry(_ name: String) throws -> Entry {
        guard let entry = entries[name] else { throw MeshFailure("missing tensor \(name)") }
        return entry
    }

    /// Reads a tensor as Float32 values in storage order (row major).
    func float32(_ name: String) throws -> [Float] {
        let entry = try entry(name)
        let count = entry.count
        guard entry.end <= data.count, entry.end > entry.begin else {
            throw MeshFailure("tensor \(name) outside file bounds")
        }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let base = raw.baseAddress!.advanced(by: entry.begin)
            switch entry.dtype {
            case "F32":
                let source = base.assumingMemoryBound(to: Float.self)
                for i in 0..<count { out[i] = Float(source[i]) }
            case "BF16":
                let source = base.assumingMemoryBound(to: UInt16.self)
                for i in 0..<count {
                    out[i] = Float(bitPattern: UInt32(source[i]) << 16)
                }
            case "F16":
                let source = base.assumingMemoryBound(to: UInt16.self)
                for i in 0..<count {
                    out[i] = Float(Float16(bitPattern: source[i]))
                }
            default:
                break
            }
        }
        if entry.dtype != "F32" && entry.dtype != "BF16" && entry.dtype != "F16" {
            throw MeshFailure("unsupported dtype \(entry.dtype) for \(name)")
        }
        return out
    }
}

struct Qwen3Config {
    let hidden: Int
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let intermediate: Int
    let layers: Int
    let vocab: Int
    let ropeTheta: Double
    let eps: Float
    let tieEmbeddings: Bool

    var group: Int { heads / kvHeads }

    static func load(directory: String) throws -> Qwen3Config {
        let url = URL(fileURLWithPath: directory).appendingPathComponent("config.json")
        let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] ?? [:]
        guard (raw["model_type"] as? String) == "qwen3" else {
            throw MeshFailure("config.json is not a Qwen3 model")
        }
        func int(_ key: String) throws -> Int {
            guard let value = raw[key] as? Int else { throw MeshFailure("missing \(key)") }
            return value
        }
        let hidden = try int("hidden_size")
        let heads = try int("num_attention_heads")
        return Qwen3Config(
            hidden: hidden,
            heads: heads,
            kvHeads: try int("num_key_value_heads"),
            headDim: (raw["head_dim"] as? Int) ?? (hidden / heads),
            intermediate: try int("intermediate_size"),
            layers: try int("num_hidden_layers"),
            vocab: try int("vocab_size"),
            ropeTheta: (raw["rope_theta"] as? Double) ?? 1_000_000.0,
            eps: Float((raw["rms_norm_eps"] as? Double) ?? 1e-6),
            tieEmbeddings: (raw["tie_word_embeddings"] as? Bool) ?? false
        )
    }
}
