"""Protocol and worker-service tests that need no model weights."""
from __future__ import annotations

import secrets
import socket
import threading
import unittest

import torch

from mesh.protocol import ProtocolError, RemoteError, connect, hello, recv_frame, send_frame
from mesh.worker import WorkerServer, WorkerService


class FakeConfig:
    hidden = 8


class FakeRunner:
    """Minimal stand-in for BlockRunner with the honest interface."""

    def __init__(self, start=0, end=2):
        self.cfg = FakeConfig()
        self.start = start
        self.end = end
        self.max_sessions = 2
        self.max_context = 16
        self.device = torch.device("cpu")
        self.calls = 0
        self.memory = {}

    def forward(self, session, start, x):
        if session not in self.memory and len(self.memory) >= self.max_sessions:
            raise ValueError("session limit reached")
        if start != self.memory.get(session, 0):
            raise ValueError("KV position mismatch")
        self.memory[session] = start + x.shape[0]
        self.calls += 1
        return x * 2

    def reset(self, session):
        self.memory.pop(session, None)

    def stats(self):
        return {"layers": [self.start, self.end], "layer_count": self.end - self.start,
                "device": "cpu", "dtype": "float32",
                "layers_executed": self.calls, "layer_tokens": 0, "tokens_processed": 0,
                "active_sessions": len(self.memory)}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.token = secrets.token_urlsafe(24)
        self.runner = FakeRunner()
        self.service = WorkerService(self.runner, "fake", self.token)
        self.server = WorkerServer(("127.0.0.1", 0), self.service)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_frame_roundtrip_preserves_blob(self):
        a, b = socket.socketpair()
        try:
            payload = b"\x00\x01\x02\x03" * 7
            send_frame(a, {"op": "x", "n": 3}, payload)
            header, blob = recv_frame(b)
            self.assertEqual(header, {"op": "x", "n": 3})
            self.assertEqual(blob, payload)
        finally:
            a.close()
            b.close()

    def test_oversized_control_frame_rejected(self):
        a, b = socket.socketpair()
        try:
            with self.assertRaises(ProtocolError):
                send_frame(a, {"pad": "x" * (2 << 20)})
        finally:
            a.close()
            b.close()

    def test_hello_accepts_valid_token(self):
        conn = connect("127.0.0.1", self.port)
        try:
            info = hello(conn, self.token)
            self.assertEqual(info["layers"], [0, 2])
        finally:
            conn.close()

    def test_hello_rejects_wrong_token(self):
        conn = connect("127.0.0.1", self.port)
        try:
            with self.assertRaises(RemoteError) as caught:
                hello(conn, "not-the-token-at-all")
            self.assertEqual(caught.exception.code, "unauthorized")
        finally:
            conn.close()

    def test_forward_requires_token(self):
        conn = connect("127.0.0.1", self.port)
        try:
            hello(conn, self.token)
            with self.assertRaises(RemoteError):
                conn.request({"op": "forward", "session": "s", "start": 0, "n": 1,
                              "token": "wrong"}, b"\x00" * 32)
        finally:
            conn.close()

    def test_forward_and_position_checks(self):
        conn = connect("127.0.0.1", self.port)
        try:
            hello(conn, self.token)
            x = torch.ones(2, 8, dtype=torch.float32)
            reply, blob = conn.request(
                {"op": "forward", "session": "s", "start": 0, "n": 2, "token": self.token},
                x.numpy().tobytes())
            self.assertEqual(reply["n"], 2)
            self.assertEqual(len(blob), 2 * 8 * 4)
            with self.assertRaises(RemoteError) as caught:
                conn.request({"op": "forward", "session": "s", "start": 9, "n": 1,
                              "token": self.token}, b"\x00" * 32)
            self.assertIn("KV position mismatch", str(caught.exception))
        finally:
            conn.close()

    def test_bad_activation_size_rejected(self):
        conn = connect("127.0.0.1", self.port)
        try:
            hello(conn, self.token)
            with self.assertRaises(RemoteError) as caught:
                conn.request({"op": "forward", "session": "s", "start": 0, "n": 1,
                              "token": self.token}, b"\x00" * 12)
            self.assertEqual(caught.exception.code, "bad_request")
        finally:
            conn.close()

    def test_second_connection_cannot_join_session(self):
        first = connect("127.0.0.1", self.port)
        second = connect("127.0.0.1", self.port)
        try:
            hello(first, self.token)
            hello(second, self.token)
            first.request({"op": "forward", "session": "shared", "start": 0, "n": 1,
                           "token": self.token}, b"\x00" * 32)
            with self.assertRaises(RemoteError) as caught:
                second.request({"op": "forward", "session": "shared", "start": 1, "n": 1,
                                "token": self.token}, b"\x00" * 32)
            self.assertEqual(caught.exception.code, "session_conflict")
        finally:
            first.close()
            second.close()

    def test_sessions_are_isolated(self):
        conn = connect("127.0.0.1", self.port)
        try:
            hello(conn, self.token)
            for session in ("a", "b"):
                conn.request({"op": "forward", "session": session, "start": 0, "n": 1,
                              "token": self.token}, b"\x00" * 32)
            # Both sessions advanced independently; 'a' is at position 1.
            conn.request({"op": "forward", "session": "a", "start": 1, "n": 1,
                          "token": self.token}, b"\x00" * 32)
            self.assertEqual(self.runner.memory, {"a": 2, "b": 1})
        finally:
            conn.close()

    def test_reset_clears_session(self):
        conn = connect("127.0.0.1", self.port)
        try:
            hello(conn, self.token)
            conn.request({"op": "forward", "session": "a", "start": 0, "n": 1,
                          "token": self.token}, b"\x00" * 32)
            conn.request({"op": "reset", "session": "a", "token": self.token})
            self.assertEqual(self.runner.memory, {})
        finally:
            conn.close()

    def test_session_limit_enforced(self):
        conn = connect("127.0.0.1", self.port)
        try:
            hello(conn, self.token)
            for session in ("a", "b"):
                conn.request({"op": "forward", "session": session, "start": 0, "n": 1,
                              "token": self.token}, b"\x00" * 32)
            with self.assertRaises(RemoteError) as caught:
                conn.request({"op": "forward", "session": "c", "start": 0, "n": 1,
                              "token": self.token}, b"\x00" * 32)
            self.assertIn("session limit", str(caught.exception))
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
