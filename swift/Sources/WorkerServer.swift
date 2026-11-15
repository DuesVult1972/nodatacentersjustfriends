import Foundation

#if canImport(Darwin)
import Darwin
#endif

/// Wire-compatible Qwen3 block worker. The same class backs the macOS binary and
/// the iOS app; only the process entry point differs.
final class MeshWorkerService {
    let runner: Qwen3Runner
    let name: String
    let token: String
    private let lock = NSLock()
    private var owners: [String: Int] = [:]
    private var requests = 0

    init(runner: Qwen3Runner, name: String, token: String) {
        self.runner = runner
        self.name = name
        self.token = token
    }

    func identity() -> [String: Any] {
        var info = runner.stats()
        info["name"] = name
        info["protocol"] = protoVersion
        info["transport"] = "tcp"
        info["pid"] = Int(getpid())
        return info
    }

    func handle(_ header: [String: Any], _ blob: Data, connection: Int) -> ([String: Any], Data) {
        let op = header["op"] as? String ?? ""

        func tokenMatches() -> Bool {
            guard let supplied = header["token"] as? String else { return false }
            return constantTimeEquals(supplied, token)
        }

        if op == "hello" {
            guard tokenMatches() else {
                return (["ok": false, "error": "unauthorized", "code": "unauthorized"], Data())
            }
            guard (header["proto"] as? Int) == protoVersion else {
                return (["ok": false, "error": "protocol version mismatch", "code": "bad_proto"], Data())
            }
            return (["ok": true, "worker": identity()], Data())
        }

        guard tokenMatches() else {
            return (["ok": false, "error": "unauthorized", "code": "unauthorized"], Data())
        }
        guard let session = header["session"] as? String, !session.isEmpty, session.count <= 128 else {
            return (["ok": false, "error": "invalid session id", "code": "bad_request"], Data())
        }

        lock.lock()
        defer { lock.unlock() }

        switch op {
        case "reset":
            runner.reset(session)
            owners.removeValue(forKey: session)
            return (["ok": true], Data())

        case "truncate":
            guard let keep = header["keep"] as? Int, keep >= 0 else {
                return (["ok": false, "error": "invalid keep", "code": "bad_request"], Data())
            }
            do {
                try runner.truncate(session, keep: keep)
            } catch {
                return (["ok": false, "error": "\(error)", "code": "bad_request"], Data())
            }
            return (["ok": true, "positions": keep], Data())

        case "stats":
            var stats = runner.stats()
            stats["name"] = name
            stats["requests"] = requests
            stats["transport"] = "tcp"
            return (["ok": true, "stats": stats], Data())

        case "forward":
            if let owner = owners[session], owner != connection {
                return (["ok": false, "error": "session owned by another connection",
                         "code": "session_conflict"], Data())
            }
            owners[session] = connection
            guard let start = header["start"] as? Int, let count = header["n"] as? Int, count > 0 else {
                return (["ok": false, "error": "invalid start/n", "code": "bad_request"], Data())
            }
            let hidden = runner.cfg.hidden
            guard start + count <= maxContext else {
                return (["ok": false, "error": "context overflow", "code": "bad_request"], Data())
            }
            guard blob.count == count * hidden * MemoryLayout<Float>.stride else {
                return (["ok": false, "error": "activation size mismatch", "code": "bad_request"], Data())
            }
            let input: [Float] = blob.withUnsafeBytes { raw in
                Array(UnsafeBufferPointer(start: raw.baseAddress!.assumingMemoryBound(to: Float.self),
                                          count: count * hidden))
            }
            guard input.allSatisfy({ $0.isFinite }) else {
                return (["ok": false, "error": "non-finite activation", "code": "bad_request"], Data())
            }
            let begin = Date()
            let output: [Float]
            do {
                output = try runner.forward(session: session, startPos: start,
                                            input: input, count: count)
            } catch {
                runner.reset(session)
                owners.removeValue(forKey: session)
                return (["ok": false, "error": "\(error)", "code": "execution_error"], Data())
            }
            let elapsed = Date().timeIntervalSince(begin) * 1000.0
            requests += 1
            let payload = output.withUnsafeBufferPointer { Data(buffer: $0) }
            let reply: [String: Any] = [
                "ok": true,
                "start": start,
                "n": count,
                "layers": runner.layerRange,
                "ms": (elapsed * 1000).rounded() / 1000,
                "worker": name,
            ]
            return (reply, payload)

        default:
            return (["ok": false, "error": "unknown op \(op)", "code": "bad_request"], Data())
        }
    }

    private func constantTimeEquals(_ a: String, _ b: String) -> Bool {
        let left = Array(a.utf8)
        let right = Array(b.utf8)
        var diff = UInt8(left.count == right.count ? 0 : 1)
        for i in 0..<max(left.count, right.count) {
            let l = i < left.count ? left[i] : 0
            let r = i < right.count ? right[i] : 0
            diff |= l ^ r
        }
        return diff == 0
    }
}

/// Threaded TCP server speaking the mesh protocol.
final class MeshWorkerServer {
    let service: MeshWorkerService
    private var listenFD: Int32 = -1
    private let acceptQueue = DispatchQueue(label: "mesh.accept")

    init(service: MeshWorkerService) { self.service = service }

    func start(host: String, port: Int) throws -> Int {
        listenFD = socket(AF_INET, SOCK_STREAM, 0)
        guard listenFD >= 0 else { throw MeshFailure("socket() failed") }
        var yes: Int32 = 1
        setsockopt(listenFD, SOL_SOCKET, SO_REUSEADDR, &yes,
                   socklen_t(MemoryLayout<Int32>.size))
        setsockopt(listenFD, SOL_SOCKET, SO_NOSIGPIPE, &yes,
                   socklen_t(MemoryLayout<Int32>.size))

        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = in_port_t(UInt16(port).bigEndian)
        if host == "0.0.0.0" {
            address.sin_addr = in_addr(s_addr: INADDR_ANY)
        } else {
            guard inet_pton(AF_INET, host, &address.sin_addr) == 1 else {
                throw MeshFailure("invalid bind address \(host)")
            }
        }
        let bindResult = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(listenFD, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindResult == 0 else { throw MeshFailure("bind() failed on port \(port)") }
        guard listen(listenFD, 32) == 0 else { throw MeshFailure("listen() failed") }

        var bound = sockaddr_in()
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bound) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(listenFD, $0, &length)
            }
        }
        let boundPort = Int(UInt16(bigEndian: bound.sin_port))

        acceptQueue.async { [weak self] in self?.acceptLoop() }
        return boundPort
    }

    private func acceptLoop() {
        while listenFD >= 0 {
            let client = accept(listenFD, nil, nil)
            if client < 0 { break }
            var yes: Int32 = 1
            setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &yes,
                       socklen_t(MemoryLayout<Int32>.size))
            let thread = Thread { [weak self] in self?.serve(client: client) }
            thread.stackSize = 1 << 20
            thread.start()
        }
    }

    private func serve(client: Int32) {
        defer { close(client) }
        var connected = true
        while connected {
            let header: [String: Any]
            let blob: Data
            do {
                (header, blob) = try recvFrame(client)
            } catch {
                return
            }
            let (reply, payload) = service.handle(header, blob, connection: Int(client))
            do {
                try sendFrame(client, reply, payload)
            } catch {
                return
            }
            if (header["op"] as? String) == "bye" { connected = false }
        }
    }

    func stop() {
        if listenFD >= 0 {
            close(listenFD)
            listenFD = -1
        }
    }
}
