"""A coordinator that disconnects must not leave its sessions' KV cache on the worker."""
from __future__ import annotations

import socket
import threading
import time
import types
import unittest

import torch

from mesh.protocol import PROTO_VERSION, recv_frame, send_frame
from mesh.worker import WorkerServer, WorkerService

TOKEN = "cleanup-test-token-0123"
HIDDEN = 8


class FakeRunner:
    """Just enough of BlockRunner to exercise the worker's session bookkeeping."""

    def __init__(self):
        self.cfg = types.SimpleNamespace(hidden=HIDDEN)
        self.device = "cpu"
        self.start, self.end = 0, 1
        self.max_context, self.max_sessions = 64, 4
        self.kv: dict[str, int] = {}

    def forward(self, session, start, x):
        self.kv[session] = start + x.shape[0]
        return x

    def reset(self, session):
        self.kv.pop(session, None)

    def stats(self):
        return {"layers": [0, 1], "layer_count": 1, "device": "cpu"}


class WorkerCleanupTests(unittest.TestCase):
    def _serve(self, runners):
        service = WorkerService(runners, name="w", token=TOKEN)
        server = WorkerServer(("127.0.0.1", 0), service)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return service, server.server_address

    def _forward_then_drop(self, address, model=None):
        sock = socket.create_connection(address)
        send_frame(sock, {"op": "hello", "proto": PROTO_VERSION, "token": TOKEN})
        self.assertTrue(recv_frame(sock)[0]["ok"])
        header = {"op": "forward", "token": TOKEN, "session": "s1", "start": 0, "n": 1}
        if model:
            header["model"] = model
        send_frame(sock, header, torch.ones(1, HIDDEN).numpy().astype("<f4").tobytes())
        self.assertTrue(recv_frame(sock)[0]["ok"])
        sock.close()  # drop without "bye" or "reset", like a crashed coordinator

    def _wait_for(self, predicate):
        deadline = time.time() + 5
        while time.time() < deadline and not predicate():
            time.sleep(0.02)
        return predicate()

    def test_disconnect_frees_session(self):
        runner = FakeRunner()
        service, address = self._serve(runner)
        self._forward_then_drop(address)
        self.assertTrue(self._wait_for(lambda: "s1" not in runner.kv and not service.owner))

    def test_disconnect_frees_session_on_every_hosted_model(self):
        a, b = FakeRunner(), FakeRunner()
        service, address = self._serve({"a": a, "b": b})
        self._forward_then_drop(address, model="b")
        self.assertTrue(self._wait_for(lambda: "s1" not in b.kv and not service.owner))


if __name__ == "__main__":
    unittest.main()
