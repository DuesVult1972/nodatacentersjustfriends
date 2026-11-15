"""Is the WebSocket framing layer safe for large frames?

Runs our WS server (mesh/wsproto.py) against a minimal WS client written here, and
sends frames of increasing size. No browser, no model: if a 139 KB frame fails to
round-trip, the bug is in the framing, not in the GPU worker.
"""
from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mesh.wsproto import WSSocket, handshake

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
RESULT = {"server": [], "errors": []}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        key = self.headers.get("Sec-WebSocket-Key")
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        self.wfile.write(
            ("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
             f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").encode())
        self.wfile.flush()
        sock = WSSocket(self.connection, "/ws")
        try:
            while True:
                data = sock.recv(1 << 20)
                if not data:
                    break
                RESULT["server"].append(len(data))
                sock.sendall(data)          # echo
        except Exception as exc:  # noqa: BLE001
            RESULT["errors"].append(f"server: {exc}")

    def log_message(self, *args) -> None:
        return


def client_frame(payload: bytes) -> bytes:
    mask = os.urandom(4)
    header = bytearray([0x82])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < (1 << 16):
        header.append(0x80 | 126)
        header += struct.pack("!H", length)
    else:
        header.append(0x80 | 127)
        header += struct.pack("!Q", length)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(header) + mask + masked


def recv_message(sock) -> bytes:
    first, second = sock.recv(2)
    length = second & 0x7F
    if length == 126:
        length = struct.unpack("!H", _read(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _read(sock, 8))[0]
    return _read(sock, length) if length else b""


def _read(sock, count: int) -> bytes:
    buffer = b""
    while len(buffer) < count:
        chunk = sock.recv(count - len(buffer))
        if not chunk:
            raise EOFError("closed")
        buffer += chunk
    return buffer


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall(
        (f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
         f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
         f"Sec-WebSocket-Version: 13\r\n\r\n").encode())
    head = b""
    while b"\r\n\r\n" not in head:
        head += sock.recv(1024)
    if b"101" not in head.split(b"\r\n")[0]:
        print("handshake failed:", head[:80])
        return 1

    sizes = [16, 4_096, 65_536, 139_264, 262_144, 1_048_576]
    failures = 0
    for size in sizes:
        payload = os.urandom(size)
        started = time.perf_counter()
        sock.sendall(client_frame(payload))
        try:
            echoed = recv_message(sock)
        except Exception as exc:  # noqa: BLE001
            print(f"{size:>9} bytes: FAILED to receive ({exc})")
            failures += 1
            break
        ok = echoed == payload
        elapsed = (time.perf_counter() - started) * 1000
        print(f"{size:>9} bytes: {'ok' if ok else 'MISMATCH'}  {elapsed:.1f} ms")
        failures += 0 if ok else 1

    sock.close()
    server.shutdown()
    print("server saw:", RESULT["server"], "errors:", RESULT["errors"])
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
