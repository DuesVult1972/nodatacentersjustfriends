"""WebSocket framing, including fragmented messages as real browsers send them.

Chrome splits any message over 64 KiB into a first frame (FIN=0) plus continuation
frames (opcode 0). Before 2026-11-15 the server took the first fragment as the whole
message and dropped the rest, which lost every phone reply larger than 64 KiB (the
1.7B prefill reply, the second prompt). These tests pin that down, both on a bare
socket and through the host's real /ws endpoint.
"""
import base64
import json
import os
import socket
import struct
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

from mesh import wsproto
from mesh.protocol import recv_frame

# Fragment layout Chrome 1xx produced for a 131,138-byte message (observed 2026-11-15).
CHROME_131K = [70748, 60252, 138]
CHUNK = 65536


def client_frame(payload: bytes, opcode: int, fin: bool) -> bytes:
    """One masked client->server frame."""
    mask = os.urandom(4)
    count = len(payload)
    head = bytearray([(0x80 if fin else 0) | opcode])
    if count < 126:
        head.append(0x80 | count)
    elif count < 65536:
        head.append(0x80 | 126)
        head += struct.pack("!H", count)
    else:
        head.append(0x80 | 127)
        head += struct.pack("!Q", count)
    body = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(head) + mask + body


def chrome_message(payload: bytes, splits=None, ping_between=False) -> bytes:
    """A binary message fragmented the way a browser does it."""
    if len(payload) <= CHUNK and not splits:
        return client_frame(payload, 0x2, True)
    sizes = list(splits) if splits else []
    if not sizes:
        rest = len(payload)
        while rest > 0:
            sizes.append(min(CHUNK, rest))
            rest -= sizes[-1]
    assert sum(sizes) == len(payload)
    out, offset = b"", 0
    for index, size in enumerate(sizes):
        piece = payload[offset:offset + size]
        offset += size
        last = index == len(sizes) - 1
        out += client_frame(piece, 0x2 if index == 0 else 0x0, last)
        if ping_between and index == 0:
            out += client_frame(b"hi", 0x9, True)
    return out


def protocol_frame(request_id: int, blob: bytes) -> bytes:
    header = json.dumps({"op": "forward", "id": request_id, "ok": True}).encode()
    return struct.pack("!II", len(header), len(blob)) + header + blob


class UnmaskTest(unittest.TestCase):
    def test_matches_per_byte_xor(self):
        for count in (0, 1, 3, 4, 5, 1023, 65537):
            payload, mask = os.urandom(count), os.urandom(4)
            expected = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            self.assertEqual(wsproto._unmask(payload, mask), expected)


class FragmentTest(unittest.TestCase):
    def setUp(self):
        self.server, self.client = socket.socketpair()
        self.ws = wsproto.WSSocket(self.server)

    def tearDown(self):
        self.server.close()
        self.client.close()

    def _send(self, data: bytes) -> None:
        threading.Thread(target=self.client.sendall, args=(data,), daemon=True).start()

    def test_chrome_fragmented_message_is_joined(self):
        payload = os.urandom(sum(CHROME_131K))
        self._send(chrome_message(payload, CHROME_131K))
        self.assertEqual(wsproto.read_message(self.server), (0x2, payload))

    def test_ping_between_fragments_is_answered_and_skipped(self):
        payload = os.urandom(200_000)
        frame = protocol_frame(7, payload)
        self._send(chrome_message(payload, ping_between=True)
                   + chrome_message(frame, ping_between=True))
        # first message read raw, second through the socket adapter
        self.assertEqual(wsproto.read_message(self.server)[1], payload)
        header, blob = recv_frame(self.ws)
        self.assertEqual((header["id"], blob), (7, payload))
        self.client.settimeout(2)
        pong = self.client.recv(16)
        self.assertEqual(pong[0] & 0x0F, 0xA)

    def test_stray_continuation_is_an_error(self):
        self._send(client_frame(b"x", 0x0, True))
        with self.assertRaises(wsproto.WSError):
            wsproto.read_message(self.server)


class HostEndpointTest(unittest.TestCase):
    """Frame-size matrix through the host's real /ws upgrade, not a bare socket."""

    def test_size_matrix_through_host_ws(self):
        from mesh.host import HostState, make_handler

        state = HostState("models/Qwen3-0.6B", 1024, "tok")
        joined = {}

        class FakeFleet:                     # the host hands every device socket to the fleet
            status = "test"

            def join(self, sock, query):
                joined[query["name"][0]] = sock
                state.done.wait(10)

        state.fleet = FakeFleet()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        sock = socket.create_connection(("127.0.0.1", server.server_address[1]))
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            sock.sendall((
                "GET /ws?token=tok&name=a HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n").encode())
            head = b""
            while b"\r\n\r\n" not in head:
                head += sock.recv(1)
            self.assertIn(b" 101 ", head.split(b"\r\n")[0])
            deadline = time.time() + 5
            while "a" not in joined and time.time() < deadline:
                time.sleep(0.02)
            conn = joined["a"]
            sizes = [16, 60_000, 65_536, 65_700, 131_138, 262_144, 1_048_576]
            for request_id, size in enumerate(sizes):
                blob = os.urandom(size)
                frame = protocol_frame(request_id, blob)
                splits = None
                if size == 131_138:     # the exact 1.7B reply, Chrome's exact layout
                    splits = [CHROME_131K[0] + len(frame) - size] + CHROME_131K[1:]
                sock.sendall(chrome_message(frame, splits))
                conn.settimeout(5)
                header, got = recv_frame(conn)
                self.assertEqual(header["id"], request_id, size)
                self.assertEqual(got, blob, size)
        finally:
            state.done.set()
            sock.close()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
