import Foundation

/// macOS entry point for the mesh worker.
///
///   meshworker-swift --model DIR --layers 13:21 --port 9101 --token SECRET --name iphone
///
/// Exits with a JSON "worker_ready" line once the GPU weights are resident, so
/// launchers can wait deterministically instead of sleeping.

var arguments: [String: String] = [:]
var index = 1
let argv = CommandLine.arguments
while index < argv.count {
    let key = argv[index]
    guard key.hasPrefix("--") else { index += 1; continue }
    let body = key.dropFirst(2)
    if let equals = body.firstIndex(of: "=") {
        // Support --key=value, which avoids argparse-style ambiguity for values
        // that start with a dash (tokens can).
        arguments[String(body[..<equals])] = String(body[body.index(after: equals)...])
        index += 1
        continue
    }
    let name = String(body)
    if index + 1 < argv.count && !argv[index + 1].hasPrefix("--") {
        arguments[name] = argv[index + 1]
        index += 2
    } else {
        arguments[name] = "true"
        index += 1
    }
}

guard let model = arguments["model"], let layerSpec = arguments["layers"],
      let token = arguments["token"] else {
    FileHandle.standardError.write(
        "usage: meshworker-swift --model DIR --layers a:b --port N --token SECRET [--name NAME]\n"
            .data(using: .utf8)!)
    exit(2)
}
if token.count < 16 {
    FileHandle.standardError.write("--token must be at least 16 characters\n".data(using: .utf8)!)
    exit(2)
}
let pieces = layerSpec.split(separator: ":")
guard pieces.count == 2, let layerStart = Int(pieces[0]), let layerEnd = Int(pieces[1]),
      layerStart >= 0, layerStart < layerEnd else {
    FileHandle.standardError.write("--layers must look like 13:21\n".data(using: .utf8)!)
    exit(2)
}
let port = Int(arguments["port"] ?? "9100") ?? 9100
let name = arguments["name"] ?? "swift-worker"

guard let engine = MetalEngine() else {
    FileHandle.standardError.write("Metal device unavailable\n".data(using: .utf8)!)
    exit(3)
}

let begin = Date()
let quantize = (arguments["quantize"] ?? "fp32").lowercased() == "int8"
let runner: Qwen3Runner
do {
    runner = try Qwen3Runner(modelDirectory: model, start: layerStart, end: layerEnd,
                             engine: engine, quantize: quantize)
} catch {
    FileHandle.standardError.write("load failed: \(error)\n".data(using: .utf8)!)
    exit(4)
}

let service = MeshWorkerService(runner: runner, name: name, token: token)
let server = MeshWorkerServer(service: service)
do {
    let boundPort = try server.start(host: arguments["host"] ?? "0.0.0.0", port: port)
    let loadSeconds = Date().timeIntervalSince(begin)
    let ready: [String: Any] = [
        "event": "worker_ready",
        "name": name,
        "port": boundPort,
        "layers": runner.layerRange,
        "device": "apple-metal",
        "gpu": engine.name,
        "dtype": "float32",
        "weights": quantize ? "int8-rowwise" : "fp32",
        "load_seconds": (loadSeconds * 1000).rounded() / 1000,
        "language": "swift",
    ]
    let data = try JSONSerialization.data(withJSONObject: ready, options: [])
    print(String(data: data, encoding: .utf8)!)
    fflush(stdout)

    if let readyFile = arguments["ready-file"] {
        let payload: [String: Any] = ["port": boundPort, "pid": Int(getpid())]
        try JSONSerialization.data(withJSONObject: payload, options: [])
            .write(to: URL(fileURLWithPath: readyFile))
    }
} catch {
    FileHandle.standardError.write("serve failed: \(error)\n".data(using: .utf8)!)
    exit(5)
}

while true {
    sleep(3600)
}
