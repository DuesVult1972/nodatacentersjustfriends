"""Minimal WebSocket server, enough for one binary frame per message.

Phones cannot accept inbound connections, so the browser dials *out* to the
coordinator. This module speaks just enough RFC 6455 to carry our existing frame
format unchanged: one WebSocket binary message == one protocol frame.

No dependencies: the handshake is a SHA-1 + base64 of the client key, and the
frame reader handles masked client frames, ping/pong and close.
"""
from __future__ import annotations

import base64
import hashlib
import struct

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WSError(Exception):
    pass


def handshake(sock) -> tuple[dict, str]:
    """Reads the HTTP upgrade request and replies 101. Returns (headers, path)."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise WSError("client closed during handshake")
        data += chunk
        if len(data) > 32_768:
            raise WSError("handshake too large")

    head, _, _rest = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    request = lines[0].split()
    if len(request) < 2 or not request[0].startswith("GET"):
        raise WSError(f"bad request line: {lines[0][:80]}")
    path = request[1]
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()

    key = headers.get("sec-websocket-key")
    if not key:
        raise WSError("missing Sec-WebSocket-Key")
    if headers.get("upgrade", "").lower() != "websocket":
        raise WSError("not a websocket upgrade")

    accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
    sock.sendall(
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n".encode()
    )
    return headers, path


def _send_frame(sock, payload: bytes, opcode: int = 0x2) -> None:
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < (1 << 16):
        header.append(126)
        header += struct.pack("!H", length)
    else:
        header.append(127)
        header += struct.pack("!Q", length)
    sock.sendall(bytes(header) + payload)


def _recv_exact(sock, count: int) -> bytes:
    buffer = b""
    while len(buffer) < count:
        chunk = sock.recv(count - len(buffer))
        if not chunk:
            raise WSError("connection closed")
        buffer += chunk
    return buffer


def _read_frame(sock) -> tuple[int, bytes]:
    first, second = _recv_exact(sock, 2)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    if length > (64 << 20):
        raise WSError(f"frame too large: {length}")
    mask = _recv_exact(sock, 4) if masked else b""
    payload = _recv_exact(sock, length) if length else b""
    if masked:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, payload


class WSSocket:
    """Socket-like adapter: `sendall` sends one binary message, `recv` reads it.

    `mesh.protocol.Connection` sends exactly one frame per `sendall` and reads
    with `recv`, so it works over this unchanged.
    """

    def __init__(self, sock, path: str = "", headers: dict | None = None):
        self.sock = sock
        self.path = path
        self.headers = headers or {}
        self._buffer = b""
        self.closed = False

    def sendall(self, data: bytes) -> None:
        if self.closed:
            raise WSError("socket closed")
        _send_frame(self.sock, bytes(data), opcode=0x2)

    def _fill(self) -> None:
        while not self._buffer:
            opcode, payload = _read_frame(self.sock)
            if opcode == 0x2:              # binary
                self._buffer = payload
            elif opcode == 0x1:            # text: not used by the protocol
                self._buffer = payload
            elif opcode == 0x8:            # close
                self.closed = True
                raise WSError("peer closed")
            elif opcode == 0x9:            # ping -> pong
                _send_frame(self.sock, payload, opcode=0xA)
            elif opcode == 0xA:            # pong: ignore
                continue

    def recv(self, count: int) -> bytes:
        if not self._buffer:
            self._fill()
        chunk, self._buffer = self._buffer[:count], self._buffer[count:]
        return chunk

    def settimeout(self, timeout) -> None:
        self.sock.settimeout(timeout)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            _send_frame(self.sock, b"", opcode=0x8)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
