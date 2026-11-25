"""Self-signed TLS for LAN serving.

WebGPU requires a *secure context*: `http://192.168.x.x` is not one, so
`navigator.gpu` is undefined there even in Safari 26. `https://` with a
self-signed certificate is — the browser warns once, the user accepts, and the
page gets a secure context (and therefore WebGPU).

The certificate carries Subject Alternative Names for every local address plus
the mDNS hostname, so the same file works whether the phone opens the IP or
`<name>.local`.
"""
from __future__ import annotations

import socket
import subprocess
from pathlib import Path

CERT_DIR = Path("certs")


def local_names() -> list[str]:
    names = ["localhost", "127.0.0.1"]
    try:
        hostname = socket.gethostname()
        if hostname:
            names.append(hostname)
            names.append(f"{hostname.split('.')[0]}.local")
    except OSError:
        pass

    names.extend(lan_addresses())
    seen, ordered = set(), []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def ensure_cert(directory: Path = CERT_DIR) -> tuple[Path, Path, bool]:
    """Creates certs/dev.crt + dev.key if absent. Returns (cert, key, created)."""
    directory.mkdir(parents=True, exist_ok=True)
    cert = directory / "dev.crt"
    key = directory / "dev.key"
    if cert.exists() and key.exists():
        return cert, key, False

    names = local_names()
    san = ",".join(
        f"IP:{name}" if name.replace(".", "").isdigit() else f"DNS:{name}"
        for name in names
    )
    command = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(key), "-out", str(cert), "-days", "365",
        "-subj", "/CN=Nodatacentersjustfriends",
        "-addext", f"subjectAltName={san}",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "could not create a certificate with openssl: "
            + (result.stderr.strip() or result.stdout.strip())[:400]
        )
    return cert, key, True


def wrap_server(server, cert: Path, key: Path) -> None:
    import ssl

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=str(cert), keyfile=str(key))
    server.socket = context.wrap_socket(server.socket, server_side=True)


def lan_addresses() -> list[str]:
    """IPv4 addresses this machine has on its local network, best first."""
    found: list[str] = []
    # The routing trick: connect a UDP socket (no packets sent) and read the
    # local address the OS chose. This is the interface that reaches the LAN.
    for probe in ("10.255.255.255", "192.168.255.255", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((probe, 1))
                address = sock.getsockname()[0]
        except OSError:
            continue
        if address and not address.startswith("127.") and address not in found:
            found.append(address)
    if found:
        return found
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if not address.startswith("127.") and address not in found:
                found.append(address)
    except OSError:
        pass
    return found
