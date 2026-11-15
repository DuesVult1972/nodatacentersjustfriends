import Foundation

// Mesh wire protocol v1, identical to the Python implementation:
//   uint32 BE json_length | json | uint32 BE blob_length | blob

let protoVersion = 1
let maxJSON = 1 << 20
let maxBlob = 64 << 20
let maxContext = 4096

struct MeshFailure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func readExactly(_ fd: Int32, _ count: Int) throws -> Data {
    if count == 0 { return Data() }
    var buffer = [UInt8](repeating: 0, count: count)
    var got = 0
    while got < count {
        let n = buffer.withUnsafeMutableBytes { ptr -> Int in
            read(fd, ptr.baseAddress!.advanced(by: got), count - got)
        }
        if n <= 0 { throw MeshFailure("peer closed connection") }
        got += n
    }
    return Data(buffer)
}

func writeAll(_ fd: Int32, _ data: Data) throws {
    try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        var sent = 0
        let total = raw.count
        while sent < total {
            let n = write(fd, raw.baseAddress!.advanced(by: sent), total - sent)
            if n <= 0 { throw MeshFailure("write failed") }
            sent += n
        }
    }
}

func beUInt32(_ value: Int) -> Data {
    var be = UInt32(value).bigEndian
    return withUnsafeBytes(of: &be) { Data($0) }
}

func decodeUInt32(_ data: Data, _ offset: Int) -> Int {
    data.withUnsafeBytes { raw -> Int in
        let base = raw.baseAddress!.advanced(by: offset)
        var value: UInt32 = 0
        memcpy(&value, base, 4)
        return Int(UInt32(bigEndian: value))
    }
}

func sendFrame(_ fd: Int32, _ header: [String: Any], _ blob: Data = Data()) throws {
    let json = try JSONSerialization.data(withJSONObject: header, options: [])
    if json.count > maxJSON { throw MeshFailure("control frame too large") }
    if blob.count > maxBlob { throw MeshFailure("activation frame too large") }
    var frame = Data()
    frame.append(beUInt32(json.count))
    frame.append(beUInt32(blob.count))
    frame.append(json)
    frame.append(blob)
    try writeAll(fd, frame)
}

func recvFrame(_ fd: Int32) throws -> ([String: Any], Data) {
    let head = try readExactly(fd, 8)
    let jsonLen = decodeUInt32(head, 0)
    let blobLen = decodeUInt32(head, 4)
    if jsonLen <= 0 || jsonLen > maxJSON { throw MeshFailure("bad control frame length \(jsonLen)") }
    if blobLen > maxBlob { throw MeshFailure("bad activation frame length \(blobLen)") }
    let jsonData = try readExactly(fd, jsonLen)
    let blob = blobLen > 0 ? try readExactly(fd, blobLen) : Data()
    guard let object = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
        throw MeshFailure("frame header must be an object")
    }
    return (object, blob)
}

@discardableResult
func sendError(_ fd: Int32, _ message: String, code: String = "error") -> Bool {
    try? sendFrame(fd, ["ok": false, "error": message, "code": code])
    return false
}
