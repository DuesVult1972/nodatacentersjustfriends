"""Qwen3 block worker: holds a contiguous layer range and per-session KV cache.

Run:
    python -m mesh.worker --model models/Qwen3-0.6B --layers 14:21 \
        --device cpu --port 9101 --token SECRET --name iphone

Security model (v1, trusted LAN): a shared bearer token authenticates the
coordinator to the worker.  Session ids are bound to the first connection that
uses them, so a second connection cannot read or advance another session's KV
cache.  Transport encryption is available with --tls-cert/--tls-key; without it
traffic is plaintext and must stay on a trusted network.
"""
from __future__ import annotations

import argparse
import hmac
import json
import socket
import socketserver
import ssl
import threading
import time

import numpy as np
import torch

from .protocol import MAX_CONTEXT, PROTO_VERSION, ProtocolError, recv_frame, send_frame
from .qwen3 import BlockRunner, load_blocks, load_config


def parse_layers(spec: str, total: int) -> tuple[int, int]:
    try:
        start, end = (int(v) for v in spec.split(":"))
    except ValueError as exc:
        raise SystemExit(f"--layers must look like 14:21 ({exc})")
    if not 0 <= start < end <= total:
        raise SystemExit(f"--layers {spec} outside model [0, {total})")
    return start, end


class WorkerService:
    def __init__(self, runners, name: str, token: str, corrupt: float = 0.0):
        if not token or len(token) < 16:
            raise SystemExit("--token must be at least 16 characters")
        # A pod member can host shards of several models: {model_id: BlockRunner}.
        self.runners = runners if isinstance(runners, dict) else {"default": runners}
        self.default_model = next(iter(self.runners))
        self.name = name
        self.token = token
        self.lock = threading.RLock()
        self.owner: dict[str, int] = {}     # session -> connection id
        self.started = time.time()
        self.requests = 0
        # Test-harness only: scales activations so the coordinator's replica
        # verification has something to catch. Never enable in normal use.
        self.corrupt = float(corrupt)

    def runner_for(self, header: dict) -> BlockRunner:
        model = header.get("model") or self.default_model
        runner = self.runners.get(model)
        if runner is None:
            raise KeyError(f"unknown model {model!r}")
        return runner

    def identity(self) -> dict:
        first = self.runners[self.default_model]
        stats = dict(first.stats())
        stats["models"] = {
            model_id: {"layers": runner.stats()["layers"],
                       "layer_count": runner.stats()["layer_count"],
                       "device": runner.stats()["device"]}
            for model_id, runner in self.runners.items()
        }
        stats.update(
            name=self.name,
            protocol=PROTO_VERSION,
            transport="tcp",
            hidden=first.cfg.hidden,
            max_context=first.max_context,
            max_sessions=first.max_sessions,
            pid=__import__("os").getpid(),
            hostname=socket.gethostname(),
        )
        return stats

    def handle(self, header: dict, blob: bytes, conn_id: int) -> tuple[dict, bytes]:
        op = header.get("op")
        if op == "hello":
            if not hmac.compare_digest(str(header.get("token", "")), self.token):
                return {"ok": False, "error": "unauthorized", "code": "unauthorized"}, b""
            if header.get("proto") != PROTO_VERSION:
                return {"ok": False, "error": "protocol version mismatch", "code": "bad_proto"}, b""
            return {"ok": True, "worker": self.identity()}, b""

        if not hmac.compare_digest(str(header.get("token", "")), self.token):
            return {"ok": False, "error": "unauthorized", "code": "unauthorized"}, b""

        session = header.get("session")
        if not isinstance(session, str) or not 1 <= len(session) <= 128:
            return {"ok": False, "error": "invalid session id", "code": "bad_request"}, b""

        try:
            runner = self.runner_for(header)
        except KeyError as exc:
            return {"ok": False, "error": str(exc), "code": "unknown_model"}, b""

        with self.lock:
            if op == "reset":
                runner.reset(session)
                self.owner.pop(session, None)
                return {"ok": True}, b""

            if op == "truncate":
                keep = header.get("keep")
                if type(keep) is not int or keep < 0:
                    return {"ok": False, "error": "invalid keep", "code": "bad_request"}, b""
                try:
                    runner.truncate(session, keep)
                except ValueError as exc:
                    return {"ok": False, "error": str(exc), "code": "bad_request"}, b""
                return {"ok": True, "positions": keep}, b""

            if op == "stats":
                own = {k: v for k, v in self.owner.items() if v == conn_id}
                stats = runner.stats()
                stats.update(requests=self.requests, sessions=own, name=self.name,
                             transport="tcp", model=header.get("model") or self.default_model)
                return {"ok": True, "stats": stats}, b""

            if op != "forward":
                return {"ok": False, "error": f"unknown op {op!r}", "code": "bad_request"}, b""

            owner = self.owner.setdefault(session, conn_id)
            if owner != conn_id:
                return {"ok": False, "error": "session owned by another connection",
                        "code": "session_conflict"}, b""

            hidden = runner.cfg.hidden
            start = header.get("start")
            n = header.get("n")
            if type(start) is not int or type(n) is not int or n < 1:
                return {"ok": False, "error": "invalid start/n", "code": "bad_request"}, b""
            if start + n > MAX_CONTEXT:
                return {"ok": False, "error": "context overflow", "code": "bad_request"}, b""
            if len(blob) != n * hidden * 4:
                return {"ok": False, "error": "activation size mismatch", "code": "bad_request"}, b""
            x = torch.frombuffer(bytearray(blob), dtype=torch.float32).reshape(n, hidden)
            if not torch.isfinite(x).all():
                return {"ok": False, "error": "non-finite activation", "code": "bad_request"}, b""

            begin = time.perf_counter()
            try:
                y = runner.forward(session, start, x.to(runner.device))
            except Exception as exc:  # noqa: BLE001 - worker must not die on bad input
                runner.reset(session)
                self.owner.pop(session, None)
                return ({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                         "code": "execution_error"}, b"")
            elapsed_ms = (time.perf_counter() - begin) * 1000.0
            if self.corrupt:
                y = y * (1.0 + self.corrupt)
            out = y.detach().to("cpu", torch.float32).numpy()
            self.requests += 1
            reply = {
                "ok": True,
                "start": start,
                "n": n,
                "layers": [runner.start, runner.end],
                "ms": round(elapsed_ms, 3),
                "worker": self.name,
            }
            return reply, np.ascontiguousarray(out, dtype="<f4").tobytes()


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        conn_id = id(self.connection)
        self.connection.settimeout(120)
        service: WorkerService = self.server.service  # type: ignore[attr-defined]
        try:
            while True:
                header, blob = recv_frame(self.connection)
                reply, out = service.handle(header, blob, conn_id)
                send_frame(self.connection, reply, out)
                if header.get("op") == "bye":
                    return
        except (ConnectionError, ProtocolError, OSError, ValueError, json.JSONDecodeError):
            return
        finally:
            with service.lock:
                for key, value in list(service.owner.items()):
                    if value == conn_id:
                        # A pod worker hosts several models; the session id may live
                        # in any of them, and reset() is a no-op where it does not.
                        for runner in service.runners.values():
                            runner.reset(key)
                        service.owner.pop(key, None)


class WorkerServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, address, service: WorkerService, tls: ssl.SSLContext | None = None):
        self.service = service
        super().__init__(address, _Handler)
        if tls is not None:
            self.socket = tls.wrap_socket(self.socket, server_side=True)


def parse_share(spec: str):
    """MODEL_ID=PATH:START:END — one shard hosted by this worker."""
    try:
        model_id, rest = spec.split("=", 1)
        path, layers = rest.rsplit(":", 2)[0], ":".join(rest.rsplit(":", 2)[1:])
        start, end = (int(v) for v in layers.split(":"))
    except ValueError as exc:
        raise SystemExit(f"--share must look like id=/path:0:13 ({exc})")
    if not model_id or not path:
        raise SystemExit("--share needs both an id and a path")
    return model_id, path, start, end


def build_runners(args) -> dict:
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    if args.share:
        specs = [parse_share(item) for item in args.share]
    else:
        cfg, _ = load_config(args.model)
        start, end = parse_layers(args.layers, cfg.layers)
        specs = [(args.model_id, args.model, start, end)]
    runners = {}
    for model_id, path, start, end in specs:
        cfg, _ = load_config(path)
        if not 0 <= start < end <= cfg.layers:
            raise SystemExit(f"{model_id}: layers {start}:{end} outside [0, {cfg.layers})")
        blocks = load_blocks(path, cfg, start, end, dtype=dtype, device=args.device)
        runners[model_id] = BlockRunner(cfg, blocks, start, device=args.device, dtype=dtype,
                                        max_sessions=args.max_sessions,
                                        max_context=args.max_context)
    return runners


def serve(args, ready_path: str | None = None) -> None:
    torch.set_num_threads(args.threads)
    runners = build_runners(args)
    service = WorkerService(runners, args.name, args.token, corrupt=args.corrupt)
    tls = None
    if args.tls_cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(args.tls_cert, args.tls_key)
    server = WorkerServer((args.host, args.port), service, tls=tls)
    first = next(iter(runners.values())).stats()
    print(json.dumps({"event": "worker_ready", "name": args.name,
                      "port": server.server_address[1],
                      "models": {k: v.stats()["layers"] for k, v in runners.items()},
                      "layers": first["layers"], "device": first["device"],
                      "dtype": first["dtype"], "tls": bool(tls)}), flush=True)
    if ready_path:
        with open(ready_path, "w") as handle:
            json.dump({"port": server.server_address[1], "pid": __import__("os").getpid()}, handle)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Qwen3 mesh block worker")
    parser.add_argument("--model", default=None, help="Qwen3 safetensors directory")
    parser.add_argument("--layers", default=None, help="layer range a:b (b exclusive)")
    parser.add_argument("--share", action="append", default=[],
                        help="host several models: id=/path:start:end (repeatable)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--name", default="worker")
    parser.add_argument("--model-id", default="default",
                        help="model identifier this shard belongs to")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--token", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-sessions", type=int, default=8)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    parser.add_argument("--corrupt", type=float, default=0.0,
                        help="TEST HARNESS ONLY: scale activations to simulate a lying peer")
    parser.add_argument("--ready-file")
    args = parser.parse_args(argv)
    serve(args, args.ready_file)


if __name__ == "__main__":
    main()
