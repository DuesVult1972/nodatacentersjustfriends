"""Command line entry points: worker, cluster demo, verification."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .coordinator import Coordinator, NodeSpec, Pipeline, plan_layers
from .qwen3 import load_config


def native_roles(args) -> set[str]:
    raw = getattr(args, "native", "") or ""
    return {item.strip() for item in raw.split(",") if item.strip()}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def environment() -> dict:
    import platform

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cpu_count": os.cpu_count(),
    }
    if torch.backends.mps.is_available():
        info["mps_device"] = "Apple Silicon GPU (Metal Performance Shaders)"
    return info


class WorkerProcess:
    """A worker running in a separate OS process, which is what a remote device is."""

    def __init__(self, name, model, layers, device, dtype="float32", threads=2,
                 corrupt: float = 0.0, model_id: str = "default"):
        self.name = name
        self.token = secrets.token_urlsafe(24)
        fd, ready = tempfile.mkstemp(prefix=f"mesh-{name}-", suffix=".json")
        os.close(fd)
        os.unlink(ready)
        self.ready_file = Path(ready)
        self.log = Path(ready).with_suffix(".log")
        self._log_handle = open(self.log, "w")
        cmd = [sys.executable, "-m", "mesh.worker",
               "--model", str(model), "--layers", f"{layers[0]}:{layers[1]}",
               "--device", device, "--dtype", dtype, "--threads", str(threads),
               "--name", name, "--host", "127.0.0.1", "--port", "0",
               f"--token={self.token}", "--corrupt", str(corrupt),
               "--model-id", model_id,
               "--ready-file", str(self.ready_file)]
        env = dict(os.environ, PYTHONPATH=str(repo_root()))
        self.proc = subprocess.Popen(cmd, stdout=self._log_handle,
                                     stderr=subprocess.STDOUT, env=env)
        self.port = self._await_ready()

    def _await_ready(self, timeout=180.0) -> int:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.ready_file.exists():
                try:
                    return int(json.loads(self.ready_file.read_text())["port"])
                except (json.JSONDecodeError, KeyError):
                    pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"worker {self.name} exited: {self._tail()}")
            time.sleep(0.05)
        raise RuntimeError(f"worker {self.name} did not start: {self._tail()}")

    def _tail(self, lines=15) -> str:
        try:
            return "\n".join(self.log.read_text().splitlines()[-lines:])
        except OSError:
            return "<no log>"

    def spec(self, layers, **extra) -> NodeSpec:
        return NodeSpec(name=self.name, host="127.0.0.1", port=self.port,
                        token=self.token, layers=tuple(layers), **extra)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._log_handle.close()

    def kill(self) -> None:
        """Simulate a device losing power / leaving the network."""
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)


class NativeWorkerProcess(WorkerProcess):
    """A Swift + Metal worker (the code path shared with the iOS app)."""

    def __init__(self, name, model, layers, binary=None, host="127.0.0.1", quantize=""):
        self.name = name
        self.token = secrets.token_urlsafe(24)
        fd, ready = tempfile.mkstemp(prefix=f"mesh-{name}-", suffix=".json")
        os.close(fd)
        os.unlink(ready)
        self.ready_file = Path(ready)
        self.log = Path(ready).with_suffix(".log")
        self._log_handle = open(self.log, "w")
        binary = str(binary or repo_root() / "swift/build/meshworker-swift")
        if not Path(binary).exists():
            raise SystemExit(
                f"native worker binary missing at {binary}; run swift/build-macos.sh first")
        cmd = [binary, "--model", str(model), "--layers", f"{layers[0]}:{layers[1]}",
               "--host", host, "--port", "0", f"--token={self.token}",
               "--name", name, "--ready-file", str(self.ready_file)]
        if quantize:
            cmd += ["--quantize", quantize]
        self.proc = subprocess.Popen(cmd, stdout=self._log_handle,
                                     stderr=subprocess.STDOUT)
        self.port = self._await_ready()


def make_pipeline(model: str, splits: dict[str, tuple[int, int]], local: str,
                  device_local="mps", device_remote="cpu", dtype="float32",
                  model_id: str = "default",
                  standby: dict[str, WorkerProcess] | None = None,
                  native: set[str] | None = None, native_binary: str | None = None,
                  corrupt: dict[str, float] | None = None,
                  native_quantize: str = "", latency_ms: float = 0.0,
                  remote_dtype: str | None = None):
    """splits: {name: (start, end)} in pipeline order. `local` names the in-process node."""
    cfg, _ = load_config(model)
    nodes, processes = [], []
    for name, (start, end) in splits.items():
        if name == local:
            nodes.append(NodeSpec(name=name, layers=(start, end), local=True,
                                  device=device_local, dtype=dtype, model_id=model_id))
        elif native and name in native:
            proc = NativeWorkerProcess(name, model, (start, end), native_binary,
                                       quantize=native_quantize)
            processes.append(proc)
            nodes.append(proc.spec((start, end), latency_ms=latency_ms, model_id=model_id))
        else:
            proc = WorkerProcess(name, model, (start, end), device_remote,
                                 remote_dtype or dtype,
                                 corrupt=(corrupt or {}).get(name, 0.0), model_id=model_id)
            processes.append(proc)
            nodes.append(proc.spec((start, end), latency_ms=latency_ms, model_id=model_id))
    for name, (start, end) in (standby or {}).items():
        proc = standby[name] if isinstance(standby[name], WorkerProcess) else None
        if proc is None:
            if native and name in native:
                proc = NativeWorkerProcess(name, model, (start, end), native_binary)
            else:
                proc = WorkerProcess(name, model, (start, end), device_remote,
                                     remote_dtype or dtype,
                                     corrupt=(corrupt or {}).get(name, 0.0),
                                     model_id=model_id)
            processes.append(proc)
        nodes.append(proc.spec((start, end), standby=True, latency_ms=latency_ms))
    try:
        pipeline = Pipeline.from_spec(model, nodes)
    except Exception:
        # Never leave spawned workers behind if the plan or handshake fails.
        for proc in processes:
            proc.stop()
        raise
    return cfg, pipeline, processes


def _apply_tls(args) -> None:
    from . import protocol

    ca = getattr(args, "tls_ca", None)
    insecure = getattr(args, "tls_insecure", False)
    if ca or insecure:
        protocol.DEFAULT_TLS = protocol.client_tls(ca, insecure)


def cmd_doctor(args) -> int:
    """Check reachability, model identity and per-stage latency before serving."""
    from .cluster import load_cluster
    from .protocol import connect, hello

    _apply_tls(args)
    cluster, cfg = load_cluster(args.nodes)
    print(json.dumps({"event": "plan", "model": cluster.model_id,
                      "nodes": cluster.describe()}, indent=2))
    rows = []
    for node in cluster.nodes:
        row = {"name": node.name, "layers": list(node.layers), "local": node.local,
               "device": node.device}
        if node.local:
            row.update(status="local", rtt_ms=None, forward_ms=None)
            rows.append(row)
            continue
        try:
            begin = time.perf_counter()
            conn = connect(node.host, node.port, timeout=args.timeout)
            info = hello(conn, node.token)
            row["rtt_ms"] = round((time.perf_counter() - begin) * 1000, 2)
            hosted = info.get("models", {})
            if hosted and cluster.model_id not in hosted:
                raise RuntimeError(f"does not host {cluster.model_id} (has {sorted(hosted)})")
            reported = (hosted[cluster.model_id]["layers"] if hosted
                        else info.get("layers"))
            if list(reported) != list(node.layers):
                raise RuntimeError(f"reports layers {reported}, plan says {node.layers}")
            hidden = int(info.get("hidden", cfg.hidden))
            probe = np.zeros((1, hidden), dtype="<f4").tobytes()
            samples = []
            for _ in range(2):
                start = time.perf_counter()
                conn.request({"op": "forward", "session": "doctor", "start": 0, "n": 1,
                              "token": node.token, "model": cluster.model_id}, probe)
                samples.append((time.perf_counter() - start) * 1000)
                conn.request({"op": "reset", "session": "doctor", "token": node.token,
                              "model": cluster.model_id})
            row["forward_ms"] = round(min(samples), 2)
            row["status"] = "ok"
            conn.close()
        except Exception as exc:  # noqa: BLE001 - the doctor reports, never raises
            row["status"] = f"FAILED: {exc}"
        rows.append(row)

    print()
    print("| node | layers | device | rtt | forward | status |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        rtt = f"{row['rtt_ms']} ms" if row.get("rtt_ms") is not None else "—"
        fwd = f"{row['forward_ms']} ms" if row.get("forward_ms") is not None else "—"
        print(f"| {row['name']} | {row['layers'][0]}:{row['layers'][1]} | {row['device']} "
              f"| {rtt} | {fwd} | {row['status']} |")

    remote = [r for r in rows if not r["local"] and r.get("forward_ms")]
    if remote:
        total = sum(r["forward_ms"] for r in remote)
        hops = len(remote)
        print()
        print(f"Estimated per-token cost: {total:.1f} ms compute + {hops} hops. "
              f"At 25 ms/hop the pipeline floor is {total + hops*25:.0f} ms "
              f"({1000/(total + hops*25):.1f} tok/s).")
    bad = [r for r in rows if str(r["status"]).startswith("FAILED")]
    if args.evidence:
        Path(args.evidence).write_text(json.dumps({"plan": cluster.describe(),
                                                  "rows": rows}, indent=2))
    return 1 if bad else 0


def cmd_chat(args) -> int:
    """Serve one prompt through a cluster described by nodes.json."""
    from .cluster import load_cluster
    from .coordinator import Pipeline
    from .qwen3 import load_config

    _apply_tls(args)
    cluster, cfg = load_cluster(args.nodes)
    pipeline = Pipeline.from_spec(cluster.model_path, cluster.nodes)
    try:
        coordinator = Coordinator(cluster.model_path, pipeline,
                                  device=args.coordinator_device or cluster.coordinator_device,
                                  dtype=getattr(torch, cluster.dtype), draft_layers=0)
        result = coordinator.generate(
            args.prompt, max_tokens=args.max_tokens, temperature=args.temperature,
            on_token=None if args.quiet else (lambda t, text: print(text, end="", flush=True)))
        if not args.quiet:
            print(flush=True)
        report = result.to_dict()
        report["cluster"] = cluster.describe()
        print(json.dumps({"event": "result", "text": result.text,
                          "tokens_per_second": report["tokens_per_second"],
                          "prompt_tokens": report["prompt_tokens"],
                          "generated_tokens": report["generated_tokens"]}))
        if args.evidence:
            Path(args.evidence).write_text(json.dumps(report, indent=2))
    finally:
        pipeline.close()
    return 0


def cmd_web(args) -> int:
    """Local browser UI over a nodes.json cluster (or a single local model)."""
    from .cluster import load_cluster
    from .coordinator import Pipeline, plan_layers
    from .qwen3 import load_config

    _apply_tls(args)
    if args.nodes:
        cluster, cfg = load_cluster(args.nodes)
        pipeline = Pipeline.from_spec(cluster.model_path, cluster.nodes)
        model_path, model_id = cluster.model_path, cluster.model_id
        device = args.coordinator_device or cluster.coordinator_device
        dtype = cluster.dtype
    else:
        cfg, _ = load_config(args.model)
        ranges = plan_layers(cfg, [1.0])
        cluster = None
        model_path, model_id = args.model, args.model_id
        device, dtype = args.coordinator_device or "mps", args.dtype
        pipeline = Pipeline.from_spec(model_path, [
            NodeSpec(name="local", layers=ranges[0], local=True, device=device,
                     dtype=dtype, model_id=model_id)])
    try:
        coordinator = Coordinator(model_path, pipeline, device=device,
                                  dtype=getattr(torch, dtype), draft_layers=args.draft_layers)
        from .webui import serve

        serve(coordinator, model_id, pipeline.plan(), host=args.host, port=args.port,
              model_path=model_path, hidden=cfg.hidden, tls=args.tls)
    finally:
        pipeline.close()
    return 0


def cmd_demo(args) -> int:
    cfg, _ = load_config(args.model)
    names = args.roles.split(",")
    weights = [float(w) for w in args.weights.split(",")]
    if len(names) != len(weights):
        raise SystemExit("--roles and --weights must have the same length")
    ranges = plan_layers(cfg, weights)
    splits = {name: ranges[i] for i, name in enumerate(names)}

    print(json.dumps({"event": "plan", "layers": cfg.layers, "splits": splits}), flush=True)
    _, pipeline, processes = make_pipeline(args.model, splits, local=names[0],
                                           device_local=args.local_device,
                                           device_remote=args.remote_device,
                                           dtype=args.dtype, native=native_roles(args),
                                           native_binary=args.native_binary,
                                           native_quantize=getattr(args, "native_quantize", ""),
                                           latency_ms=getattr(args, "latency_ms", 0.0),
                                           remote_dtype=getattr(args, "remote_dtype", None))
    try:
        coordinator = Coordinator(args.model, pipeline, device=args.coordinator_device,
                                  dtype=getattr(torch, args.dtype),
                                  draft_layers=getattr(args, "draft_layers", 0))
        print(json.dumps({"event": "connected", "plan": pipeline.plan(),
                          "environment": environment()}), flush=True)
        result = coordinator.generate(
            args.prompt, max_tokens=args.max_tokens, temperature=args.temperature,
            top_p=args.top_p, seed=args.seed,
            prefill_chunk=args.prefill_chunk,
            verify_every=getattr(args, "verify_every", 0),
            speculate_k=getattr(args, "speculate_k", 0),
            on_token=None if args.quiet else (lambda tok, text: print(text, end="", flush=True)),
        )
        if not args.quiet:
            print("\n", flush=True)
        report = result.to_dict()
        report["environment"] = environment()
        report["splits"] = {k: list(v) for k, v in splits.items()}
        report["prompt"] = args.prompt
        print(json.dumps({"event": "result", "result": report}, indent=2))
        if args.evidence:
            path = Path(args.evidence)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2))
            print(f"evidence written to {path}", file=sys.stderr)
    finally:
        for proc in processes:
            proc.stop()
        pipeline.close()
    return 0


def cmd_verify(args) -> int:
    """Compare the distributed pipeline against a transformers oracle."""
    from .reference import Reference

    cfg, _ = load_config(args.model)
    names = args.roles.split(",")
    weights = [float(w) for w in args.weights.split(",")]
    ranges = plan_layers(cfg, weights)
    splits = {name: ranges[i] for i, name in enumerate(names)}

    _, pipeline, processes = make_pipeline(args.model, splits, local=names[0],
                                           device_local=args.local_device,
                                           device_remote=args.remote_device,
                                           dtype=args.dtype, native=native_roles(args),
                                           native_binary=args.native_binary,
                                           native_quantize=getattr(args, "native_quantize", ""),
                                           latency_ms=getattr(args, "latency_ms", 0.0),
                                           remote_dtype=getattr(args, "remote_dtype", None))
    try:
        coordinator = Coordinator(args.model, pipeline, device=args.coordinator_device,
                                  dtype=getattr(torch, args.dtype),
                                  draft_layers=getattr(args, "draft_layers", 0))
        ids = coordinator.chat_ids(args.prompt)
        result = coordinator.generate_ids(ids, max_tokens=args.max_tokens, temperature=0.0)

        reference = Reference(args.model, dtype=torch.float32)
        ref_logits, ref_hidden = reference.prefill(ids)
        ref_tokens = reference.greedy(ids, steps=args.max_tokens)

        # Compare the pipeline's final hidden state (after the model's final norm)
        # against the oracle for the whole prompt.
        session = secrets.token_hex(8)
        hidden = coordinator.embed.index_select(0, torch.tensor(ids)).float()
        hidden = pipeline.forward(session, 0, hidden).float()
        hidden = (hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True)
                                       + coordinator.cfg.eps)) * coordinator.norm.float()
        hidden = hidden.numpy()

        ours = result.tokens[len(ids):]
        limit = min(len(ours), len(ref_tokens))
        verdict = {
            "prompt_tokens": len(ids),
            "generated": len(ours),
            "reference_generated": ref_tokens,
            "distributed_generated": ours,
            "tokens_match": ours[:limit] == ref_tokens[:limit],
            "max_hidden_abs_diff": float(abs(hidden - ref_hidden).max()),
            "max_hidden_rel_diff": float(
                (abs(hidden - ref_hidden) / (abs(ref_hidden) + 1e-6)).max()),
            "plan": pipeline.plan(),
            "stats": pipeline.stats(),
            "text": result.text,
        }
        print(json.dumps(verdict, indent=2))
        if args.evidence:
            path = Path(args.evidence)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(verdict, indent=2))
        return 0 if verdict["tokens_match"] else 3
    finally:
        for proc in processes:
            proc.stop()
        pipeline.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mesh", description="Qwen3 peer-to-peer inference mesh")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run a distributed generation on this machine")
    demo.add_argument("--model", default="models/Qwen3-0.6B")
    demo.add_argument("--prompt", default="Explain in two sentences why the sky is blue.")
    demo.add_argument("--roles", default="mac,iphone,ipad")
    demo.add_argument("--weights", default="2,1.2,1")
    demo.add_argument("--local-device", default="mps", choices=["cpu", "mps"])
    demo.add_argument("--remote-device", default="cpu", choices=["cpu", "mps"])
    demo.add_argument("--coordinator-device", default="cpu", choices=["cpu", "mps"])
    demo.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    demo.add_argument("--remote-dtype", default=None, choices=["float32", "bfloat16"],
                      help="dtype for remote workers (CPU bf16 is slow in torch)")
    demo.add_argument("--max-tokens", type=int, default=24)
    demo.add_argument("--temperature", type=float, default=0.0)
    demo.add_argument("--top-p", type=float, default=0.9)
    demo.add_argument("--seed", type=int, default=None)
    demo.add_argument("--prefill-chunk", type=int, default=None)
    demo.add_argument("--latency-ms", type=float, default=0.0,
                      help="artificial one-way delay per direction on remote stages")
    demo.add_argument("--draft-layers", type=int, default=0,
                      help="early-exit draft depth for speculative decoding (0=off)")
    demo.add_argument("--speculate-k", type=int, default=0,
                      help="draft tokens per pipeline round trip (requires --draft-layers)")
    demo.add_argument("--verify-every", type=int, default=0,
                      help="mirror every token through the replica and compare")
    demo.add_argument("--native", default="", help="comma separated roles to run as Swift/Metal workers")
    demo.add_argument("--native-binary", default=None)
    demo.add_argument("--native-quantize", default="", choices=["", "int8"])
    demo.add_argument("--quiet", action="store_true")
    demo.add_argument("--evidence")
    demo.set_defaults(func=cmd_demo)

    verify = sub.add_parser("verify", help="compare distributed output against transformers")
    verify.add_argument("--model", default="models/Qwen3-0.6B")
    verify.add_argument("--prompt", default="What is the capital of France?")
    verify.add_argument("--roles", default="mac,iphone,ipad")
    verify.add_argument("--weights", default="2,1.2,1")
    verify.add_argument("--local-device", default="cpu", choices=["cpu", "mps"])
    verify.add_argument("--remote-device", default="cpu", choices=["cpu", "mps"])
    verify.add_argument("--coordinator-device", default="cpu", choices=["cpu", "mps"])
    verify.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    verify.add_argument("--max-tokens", type=int, default=8)
    verify.add_argument("--prefill-chunk", type=int, default=None)
    verify.add_argument("--latency-ms", type=float, default=0.0,
                      help="artificial one-way delay per direction on remote stages")
    verify.add_argument("--draft-layers", type=int, default=0,
                      help="early-exit draft depth for speculative decoding (0=off)")
    verify.add_argument("--speculate-k", type=int, default=0,
                      help="draft tokens per pipeline round trip (requires --draft-layers)")
    verify.add_argument("--verify-every", type=int, default=0)
    verify.add_argument("--native", default="", help="comma separated roles to run as Swift/Metal workers")
    verify.add_argument("--native-binary", default=None)
    verify.add_argument("--native-quantize", default="", choices=["", "int8"])
    verify.add_argument("--evidence")
    verify.set_defaults(func=cmd_verify)

    fail = sub.add_parser("failover", help="kill a worker mid-generation and recover")
    fail.add_argument("--model", default="models/Qwen3-0.6B")
    fail.add_argument("--prompt", default="Name three primary colours.")
    fail.add_argument("--roles", default="mac,iphone,ipad")
    fail.add_argument("--weights", default="2,1.2,1")
    fail.add_argument("--victim", default=None, help="worker to kill (default: second role)")
    fail.add_argument("--kill-after", type=int, default=3)
    fail.add_argument("--max-tokens", type=int, default=12)
    fail.add_argument("--local-device", default="cpu", choices=["cpu", "mps"])
    fail.add_argument("--remote-device", default="cpu", choices=["cpu", "mps"])
    fail.add_argument("--coordinator-device", default="cpu", choices=["cpu", "mps"])
    fail.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    fail.add_argument("--check-reference", action="store_true", default=True)
    fail.add_argument("--quiet", action="store_true")
    fail.add_argument("--evidence")

    cheat = sub.add_parser("cheat", help="detect a lying worker with replica verification")
    cheat.add_argument("--model", default="models/Qwen3-0.6B")
    cheat.add_argument("--prompt", default="Name the largest planet in the solar system.")
    cheat.add_argument("--roles", default="mac,iphone,ipad")
    cheat.add_argument("--weights", default="2,1.2,1")
    cheat.add_argument("--victim", default=None)
    cheat.add_argument("--corrupt", type=float, default=0.05)
    cheat.add_argument("--max-tokens", type=int, default=8)
    cheat.add_argument("--local-device", default="cpu", choices=["cpu", "mps"])
    cheat.add_argument("--remote-device", default="cpu", choices=["cpu", "mps"])
    cheat.add_argument("--coordinator-device", default="cpu", choices=["cpu", "mps"])
    cheat.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    cheat.add_argument("--check-reference", action="store_true", default=True)
    cheat.add_argument("--quiet", action="store_true")
    cheat.add_argument("--evidence")

    doctor = sub.add_parser("doctor", help="check a nodes.json cluster before serving")
    doctor.add_argument("--nodes", required=True)
    doctor.add_argument("--timeout", type=float, default=10.0)
    doctor.add_argument("--tls-ca")
    doctor.add_argument("--tls-insecure", action="store_true")
    doctor.add_argument("--evidence")
    doctor.set_defaults(func=cmd_doctor)

    host = sub.add_parser("host", help="serve a browser worker page over WebSocket")
    host.add_argument("--model", default="models/Qwen3-0.6B")
    host.add_argument("--layers", default="0:4", help="layer range the browser runs")
    host.add_argument("--token", default=None)
    host.add_argument("--host", default="0.0.0.0")
    host.add_argument("--port", type=int, default=8770)
    host.add_argument("--tls", action="store_true")
    host.add_argument("--check", action="store_true",
                      help="wait for the devices, then verify the whole pipeline")
    host.add_argument("--workers", type=int, default=1,
                      help="how many browser workers to wait for (--plan auto: the minimum; more may join)")
    host.add_argument("--phone-layers", type=int, default=0,
                      help="layers the phones run in total (default 8 per device)")
    host.add_argument("--generate", action="store_true",
                      help="generate text through the phones + this Mac")
    host.add_argument("--prompt", default="In two sentences, what is a peer-to-peer "
                                          "inference pod?")
    host.add_argument("--max-tokens", type=int, default=48)
    host.add_argument("--plan", choices=["even", "auto", "throughput"], default="even",
                      help="even: --phone-layers split evenly; auto: measure every "
                           "device and place layers to minimise time per token; "
                           "throughput: same, but minimise the slowest stage (several "
                           "chats at once)")
    host.add_argument("--desktop-budget-mb", type=int, default=0,
                      help="MB of layers a laptop/desktop browser worker may hold "
                           "(default 1500; ~2500 suits an 8 GB Mac)")
    host.add_argument("--budget", action="append", default=[], metavar="KIND=MB",
                      help="memory limit for one kind of device, e.g. ios=600 ios-webgl=200 "
                           "desktop-webgl=600 (kinds: ios, ios-webgl, ios-cpu, desktop, "
                           "desktop-webgl, desktop-cpu); repeatable")
    host.add_argument("--grace", type=float, default=30.0,
                      help="--plan auto: seconds a dropped device keeps its seat before "
                           "a standby takes it or the host re-plans")
    host.add_argument("--settle", type=float, default=3.0,
                      help="--plan auto: wait this long after the last device joins before planning")
    host.add_argument("--load-idle", type=float, default=45.0,
                      help="--plan auto: a device silent this long while loading is dropped")
    host.add_argument("--mac-int8", action="store_true",
                      help="layers beyond what fits in float16 are kept as int8 (half the "
                           "memory, ~2x slower each); the rest stay float16")
    host.add_argument("--draft-model", default="",
                      help="small model of the same family for streaming speculation "
                           "(e.g. models/Qwen3-0.6B); chats with mode=stream use it")
    host.add_argument("--light", default="",
                      help="small model for Light mode on the friends page "
                           "(e.g. models/Qwen3-1.7B, ~1.5 GB on the Mac, 4-bit)")
    host.add_argument("--bits", type=int, choices=[8, 4], default=8,
                      help="device slices: 8 = int8 (default), 4 = Q4 (64-weight groups), "
                           "half the memory; needed for models like Qwen3-14B")
    host.add_argument("--mac-max-layers", type=int, default=0,
                      help="cap on layers this Mac runs under --plan auto (0 = by memory)")
    host.add_argument("--chat", action="store_true",
                      help="serve a chat box that runs prompts through the phones")
    host.add_argument("--rows", type=int, default=1,
                      help="activation rows per check (2 = prefill-like)")
    host.set_defaults(func=None)

    link = sub.add_parser("link", help="print a LAN link (and .webloc) for a phone")
    link.add_argument("--port", type=int, default=8765)
    link.add_argument("--path", default="/gpu/selftest?start=0&end=28")
    link.add_argument("--out", default=None)
    link.add_argument("--airdrop", action="store_true")
    link.add_argument("--worker", action="store_true",
                      help="link to the /worker page of a running `mesh host`")
    link.add_argument("--json", action="store_true")
    link.set_defaults(func=None)

    web = sub.add_parser("web", help="browser chat UI over a cluster")
    web.add_argument("--nodes", default=None, help="nodes.json (omit for a local-only model)")
    web.add_argument("--model", default="models/Qwen3-0.6B")
    web.add_argument("--model-id", default="local")
    web.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    web.add_argument("--coordinator-device", default=None, choices=["cpu", "mps"])
    web.add_argument("--draft-layers", type=int, default=0)
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--tls", action="store_true",
                     help="serve HTTPS with a self-signed cert (WGPU needs a secure "
                          "context; plain http on a LAN IP disables WebGPU)")
    web.add_argument("--tls-ca")
    web.add_argument("--tls-insecure", action="store_true")
    web.set_defaults(func=cmd_web)

    plan = sub.add_parser("plan", help="can this cluster run that model, and how fast?")
    plan.add_argument("--config", required=True, help="model config.json (no weights needed)")
    plan.add_argument("--nodes", required=True)
    plan.add_argument("--dtype", default="bfloat16",
                      choices=["float32", "bfloat16", "int8", "int4"])
    plan.add_argument("--rtt-ms", type=float, default=25.0)
    plan.add_argument("--evidence")
    plan.set_defaults(func=None)

    chat = sub.add_parser("chat", help="serve a prompt through a nodes.json cluster")
    chat.add_argument("--nodes", required=True)
    chat.add_argument("--prompt", default="Explain what a peer-to-peer inference pod is.")
    chat.add_argument("--max-tokens", type=int, default=32)
    chat.add_argument("--temperature", type=float, default=0.0)
    chat.add_argument("--coordinator-device", default=None, choices=["cpu", "mps"])
    chat.add_argument("--tls-ca")
    chat.add_argument("--tls-insecure", action="store_true")
    chat.add_argument("--quiet", action="store_true")
    chat.add_argument("--evidence")
    chat.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    if args.command == "host":
        import secrets as _secrets

        from .host import serve_host

        start, end = (int(v) for v in args.layers.split(":"))
        if args.draft_model:
            import os as _os
            _os.environ["NODATACENTERSJUSTFRIENDS_DRAFT"] = args.draft_model
        if args.light:
            import os as _os
            _os.environ["NODATACENTERSJUSTFRIENDS_LIGHT"] = args.light
        return serve_host(args.model, (start, end), args.token or _secrets.token_urlsafe(16),
                          args.host, args.port, args.tls, args.check,
                          workers=args.workers, phone_layers=args.phone_layers,
                          generate=args.generate, prompt=args.prompt,
                          max_tokens=args.max_tokens, rows=args.rows, chat=args.chat,
                          plan=args.plan, mac_max_layers=args.mac_max_layers,
                          desktop_budget_mb=args.desktop_budget_mb,
                          budgets={k: int(v) for k, v in (b.split("=", 1) for b in args.budget)},
                          grace=args.grace, settle=args.settle, load_idle=args.load_idle,
                          mac_int8=args.mac_int8, bits=args.bits)
    if args.command == "link":
        from .link import main as link_main

        return link_main(["--port", str(args.port), "--path", args.path]
                         + (["--worker"] if args.worker else [])
                         + (["--out", args.out] if args.out else [])
                         + (["--airdrop"] if args.airdrop else [])
                         + (["--json"] if args.json else []))
    if args.command == "plan":
        from .capacity import main as capacity_main

        return capacity_main(["--config", args.config, "--nodes", args.nodes,
                              "--dtype", args.dtype, "--rtt-ms", str(args.rtt_ms)]
                             + (["--evidence", args.evidence] if args.evidence else []))
    if args.command == "cheat":
        from .cheat_demo import cmd_cheat

        return cmd_cheat(args)
    if args.command == "failover":
        from .failover_demo import cmd_failover

        return cmd_failover(args)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
