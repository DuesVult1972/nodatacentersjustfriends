import Foundation
import SwiftUI
import UIKit

/// iOS worker app: runs the same `MeshWorkerService` as the macOS binary.
///
/// UNVERIFIED: this target has never been compiled or signed in this
/// environment because full Xcode is not installed. The shared sources it
/// depends on (Protocol/SafeTensors/MetalEngine/Qwen3Runner/WorkerServer) do
/// compile and run on macOS against real Qwen3 weights.
@main
struct MeshWorkerApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}

struct ContentView: View {
    @StateObject private var model = WorkerModel()

    var body: some View {
        NavigationStack {
            Form {
                Section("Worker") {
                    TextField("Worker token", text: $model.token)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("Layer range (e.g. 13:21)", text: $model.layers)
                        .keyboardType(.numbersAndPunctuation)
                    TextField("Port", value: $model.port, format: .number)
                    TextField("Worker name", text: $model.name)
                }
                Section("Device") {
                    LabeledContent("GPU", value: model.gpuName)
                    LabeledContent("Model", value: model.modelState)
                    Toggle("Dim screen while serving", isOn: $model.dimScreen)
                    Toggle("Keep screen awake", isOn: $model.keepAwake)
                }
                Section {
                    Button(model.running ? "Stop worker" : "Start worker") {
                        model.running ? model.stop() : model.start()
                    }
                    .disabled(!model.canStart)
                } footer: {
                    Text(model.status)
                }
                Section("Limits") {
                    Text("iOS suspends background apps. This worker only runs while the "
                         + "app is in the foreground; a dimmed screen still uses "
                         + "LCD backlight power and the device may throttle when hot.")
                        .font(.footnote)
                }
            }
            .navigationTitle("Nodatacentersjustfriends Worker")
            .onDisappear { model.stop() }
        }
    }
}

@MainActor
final class WorkerModel: ObservableObject {
    @Published var token = ""
    @Published var layers = "13:21"
    @Published var port = 9200
    @Published var name = UIDevice.current.name
    @Published var status = "Idle"
    @Published var running = false
    @Published var dimScreen = true
    @Published var keepAwake = true
    @Published var modelState = "not loaded"

    private var server: MeshWorkerServer?
    private var previousBrightness: CGFloat?

    var gpuName: String { MTLCreateSystemDefaultDevice()?.name ?? "unavailable" }

    var canStart: Bool {
        !running && token.count >= 16 && layerRange != nil && port > 1023 && modelDirectory != nil
    }

    private var layerRange: (Int, Int)? {
        let parts = layers.split(separator: ":")
        guard parts.count == 2, let start = Int(parts[0]), let end = Int(parts[1]),
              start >= 0, start < end else { return nil }
        return (start, end)
    }

    /// Weights must be copied into the app's Documents directory
    /// (Qwen3-0.6B/model.safetensors + config.json) via Finder file sharing.
    private var modelDirectory: String? {
        let root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let candidate = root.appendingPathComponent("Qwen3-0.6B")
        let path = candidate.appendingPathComponent("model.safetensors").path
        return FileManager.default.fileExists(atPath: path) ? candidate.path : nil
    }

    func start() {
        guard let range = layerRange, let directory = modelDirectory,
              let engine = MetalEngine() else {
            status = "Missing weights, layer range, or Metal device"
            return
        }
        do {
            status = "Loading weights onto the GPU…"
            let runner = try Qwen3Runner(modelDirectory: directory, start: range.0,
                                         end: range.1, engine: engine)
            modelState = "\(range.0)..<\(range.1) resident"
            let service = MeshWorkerService(runner: runner, name: name, token: token)
            let server = MeshWorkerServer(service: service)
            let bound = try server.start(host: "0.0.0.0", port: port)
            self.server = server
            running = true
            status = "Serving layers \(range.0)..<\(range.1) on port \(bound)"
            applyScreenPolicy()
        } catch {
            status = "Failed: \(error)"
            running = false
        }
    }

    func stop() {
        server?.stop()
        server = nil
        running = false
        status = "Stopped"
        restoreScreenPolicy()
    }

    private func applyScreenPolicy() {
        UIApplication.shared.isIdleTimerDisabled = keepAwake
        if dimScreen {
            previousBrightness = UIScreen.main.brightness
            UIScreen.main.brightness = 0.01
        }
    }

    private func restoreScreenPolicy() {
        UIApplication.shared.isIdleTimerDisabled = false
        if let previous = previousBrightness {
            UIScreen.main.brightness = previous
            previousBrightness = nil
        }
    }
}
