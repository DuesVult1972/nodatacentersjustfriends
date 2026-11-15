"""Loading devices: everyone gets their layers at once, and a dropped device is
reported instead of taking the host down."""
from __future__ import annotations

import socket
import threading
import types
import unittest

from mesh.host import load_workers
from mesh.protocol import Connection, recv_frame, send_frame


def _state(conns):
    return types.SimpleNamespace(workers=conns)


class LoadWorkersTests(unittest.TestCase):
    def test_all_assignments_go_out_before_any_reply_is_awaited(self):
        host_a, dev_a = socket.socketpair()
        host_b, dev_b = socket.socketpair()
        b_has_hello = threading.Event()

        def device_a():
            header, _ = recv_frame(dev_a)
            # Only answer once device B has its assignment too: if the host
            # waited for A before sending to B, this would deadlock.
            self.assertTrue(b_has_hello.wait(5), "B never got its layers")
            send_frame(dev_a, {"op": "hello", "ok": True, "start": header["start"]})

        def device_b():
            header, _ = recv_frame(dev_b)
            b_has_hello.set()
            send_frame(dev_b, {"op": "hello", "ok": True, "start": header["start"]})

        threads = [threading.Thread(target=device_a), threading.Thread(target=device_b)]
        for t in threads:
            t.start()
        state = _state({"a": Connection(host_a, "a"), "b": Connection(host_b, "b")})
        failed = load_workers(state, ["a", "b"], [(0, 4), (4, 8)], "tok", "m")
        for t in threads:
            t.join(5)
        self.assertEqual(failed, [])

    def test_a_device_that_drops_while_loading_is_reported_not_fatal(self):
        host_ok, dev_ok = socket.socketpair()
        host_gone, dev_gone = socket.socketpair()

        def device_ok():
            recv_frame(dev_ok)
            send_frame(dev_ok, {"op": "hello", "ok": True})

        def device_gone():
            recv_frame(dev_gone)
            dev_gone.close()  # the phone locks its screen mid-download

        threads = [threading.Thread(target=device_ok), threading.Thread(target=device_gone)]
        for t in threads:
            t.start()
        state = _state({"ok": Connection(host_ok, "ok"),
                        "gone": Connection(host_gone, "gone")})
        failed = load_workers(state, ["ok", "gone"], [(0, 4), (4, 8)], "tok", "m")
        for t in threads:
            t.join(5)
        self.assertEqual(failed, ["gone"])

    def test_a_device_that_refuses_is_reported(self):
        host_s, dev_s = socket.socketpair()

        def device():
            recv_frame(dev_s)
            send_frame(dev_s, {"op": "hello", "ok": False, "error": "no WebGPU"})

        t = threading.Thread(target=device)
        t.start()
        failed = load_workers(_state({"x": Connection(host_s, "x")}), ["x"], [(0, 4)],
                              "tok", "m")
        t.join(5)
        self.assertEqual(failed, ["x"])


if __name__ == "__main__":
    unittest.main()
