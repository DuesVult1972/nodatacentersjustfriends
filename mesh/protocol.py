"""Mesh wire protocol v1.

Frame layout (big endian):
    uint32 json_length | json bytes | uint32 blob_length | blob bytes

The JSON header carries control fields, the blob carries activations as raw
float32 little endian rows.  Binary payloads keep the per-token cost at
4 bytes/value instead of ~18 bytes/value for JSON numbers.
"""
from __future__ import annotations

import json
import socket
import ssl
import struct

PROTO_VERSION = 1
MAX_JSON = 1 << 20        # 1 MiB of control JSON
MAX_BLOB = 64 << 20       # 64 MiB of activation payload
MAX_CONTEXT = 4096


class ProtocolError(RuntimeError):
    pass


class RemoteError(RuntimeError):
    """A worker returned ok=false."""

    def __init__(self, message, code="error"):
        super().__init__(message)
        self.code = code


class AuthError(RemoteError):
    pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        chunk = sock.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed connection")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def send_frame(sock: socket.socket, header: dict, blob: bytes = b"") -> None:
    raw = json.dumps(header, separators=(",", ":")).encode()
    if len(raw) > MAX_JSON:
        raise ProtocolError("control frame too large")
    if len(blob) > MAX_BLOB:
        raise ProtocolError("activation frame too large")
    sock.sendall(struct.pack("!II", len(raw), len(blob)) + raw + blob)


def recv_frame(sock: socket.socket):
    json_len, blob_len = struct.unpack("!II", _recv_exact(sock, 8))
    if json_len == 0 or json_len > MAX_JSON:
        raise ProtocolError(f"bad control frame length {json_len}")
    if blob_len > MAX_BLOB:
        raise ProtocolError(f"bad activation frame length {blob_len}")
    header = json.loads(_recv_exact(sock, json_len))
    blob = _recv_exact(sock, blob_len) if blob_len else b""
    if not isinstance(header, dict):
        raise ProtocolError("frame header must be an object")
    return header, blob


class Connection:
    """Synchronous, single-flight connection to one peer."""

    def __init__(self, sock: socket.socket, peer: str = ""):
        self.sock = sock
        self.peer = peer
        self.bytes_sent = 0
        self.bytes_received = 0
        self.frames = 0

    def request(self, header: dict, blob: bytes = b"") -> tuple[dict, bytes]:
        send_frame(self.sock, header, blob)
        self.bytes_sent += len(blob)
        reply, rblob = recv_frame(self.sock)
        self.bytes_received += len(rblob)
        self.frames += 1
        if not reply.get("ok", False):
            message = str(reply.get("error", "worker error"))
            code = str(reply.get("code", "error"))
            if code == "unauthorized":
                raise AuthError(message, code)
            raise RemoteError(message, code)
        return reply, rblob

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# Process-wide client TLS context, set by the CLI from --tls-ca/--tls-insecure.
DEFAULT_TLS: ssl.SSLContext | None = None


def connect(host: str, port: int, timeout: float = 180.0,
            tls: ssl.SSLContext | None = None) -> Connection:
    tls = tls or DEFAULT_TLS
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if tls is not None:
        sock = tls.wrap_socket(sock, server_hostname=host)
    return Connection(sock, f"{host}:{port}")


def client_tls(ca_file: str | None = None, insecure: bool = False) -> ssl.SSLContext:
    """Client side TLS. `insecure` skips verification (self-signed, MVP only)."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if insecure:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    elif ca_file:
        context.load_verify_locations(ca_file)
    else:
        context.load_default_certs()
    return context


def hello(conn: Connection, token: str) -> dict:
    reply, _ = conn.request(
        {"op": "hello", "proto": PROTO_VERSION, "token": token, "role": "coordinator"}
    )
    info = reply.get("worker")
    if not isinstance(info, dict):
        raise ProtocolError("worker hello missing identity")
    return info
