"""Frame format tests (the wire format device pages and the host share); no model weights."""
from __future__ import annotations

import socket
import unittest

from mesh.protocol import ProtocolError, recv_frame, send_frame


class FrameTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
