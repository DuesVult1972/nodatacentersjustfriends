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


MAX_MESSAGE = 64 << 20


def _unmask(payload: bytes, mask: bytes) -> bytes:
    """XOR the whole payload at once; a per-byte Python loop costs ~0.1 s per MB."""
    if not payload:
        return payload
    count = len(payload)
    key = (mask * (count // 4 + 1))[:count]
    return (int.from_bytes(payload, "little") ^ int.from_bytes(key, "little")).to_bytes(
        count, "little")


def _read_frame(sock) -> tuple[bool, int, bytes]:
    """Reads one wire frame. Returns (fin, opcode, payload); fragments are NOT joined."""
    first, second = _recv_exact(sock, 2)
    fin = bool(first & 0x80)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    if length > MAX_MESSAGE:
        raise WSError(f"frame too large: {length}")
    mask = _recv_exact(sock, 4) if masked else b""
    payload = _recv_exact(sock, length) if length else b""
    if masked:
        payload = _unmask(payload, mask)
    return fin, opcode, payload


def read_message(sock, on_ping=None) -> tuple[int, bytes]:
    """Reads one whole message, joining fragments (RFC 6455 §5.4).

    Browsers fragment large messages: Chrome splits anything over 64 KiB into a
    first frame (opcode 1/2, FIN=0) plus continuation frames (opcode 0). Control
    frames (ping/pong/close) may arrive between fragments and are handled in place.
    Returns (opcode, payload) with opcode 1, 2 or 8 (close).
    """
    parts: list[bytes] = []
    size = 0
    message_opcode = None
    while True:
        fin, opcode, payload = _read_frame(sock)
        if opcode & 0x8:                       # control frame: never fragmented
            if opcode == 0x8:
                return 0x8, payload
            if opcode == 0x9 and on_ping is not None:
                on_ping(payload)
            continue
        if opcode == 0x0:
            if message_opcode is None:
                raise WSError("continuation frame without a message to continue")
        else:
            if message_opcode is not None:
                raise WSError("new message started before the last one finished")
            message_opcode = opcode
        size += len(payload)
        if size > MAX_MESSAGE:
            raise WSError(f"message too large: {size}")
        parts.append(payload)
        if fin:
            return message_opcode, b"".join(parts)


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
            opcode, payload = read_message(
                self.sock, on_ping=lambda data: _send_frame(self.sock, data, opcode=0xA))
            if opcode == 0x8:              # close
                self.closed = True
                raise WSError("peer closed")
            self._buffer = payload         # binary (text is not used by the protocol)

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
        # shutdown() really ends the connection: close() only drops this
        # reference, and the HTTP server's own references kept the socket open,
        # so a dropped page never noticed (it kept loading and never
        # reconnected), and a thread blocked reading it was never woken.
        try:
            import socket as _socket

            self.sock.shutdown(_socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
