"""Shareable device links: LAN URL + a .webloc you can AirDrop.

`python -m mesh.cli link` prints the address a phone can open, checks that the
server is actually listening on it, and writes a Safari link file to the Desktop
that AirDrop will hand to an iPhone or iPad.

There is no authentication on the web UI, so the link is only as private as the
network it is on. Use it on your own Wi-Fi, not on café Wi-Fi.
"""
from __future__ import annotations

import json
import plistlib
import socket
import subprocess
import sys
from pathlib import Path

DEFAULT_PATH = "/gpu/selftest?start=0&end=28"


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


def port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def write_webloc(path: Path, url: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        plistlib.dump({"URL": url}, handle)
    return path


def build_link(host: str, port: int, path: str = DEFAULT_PATH) -> str:
    if not path.startswith("/"):
        path = "/" + path
    return f"http://{host}:{port}{path}"


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Make a link for a phone or tablet")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--path", default=DEFAULT_PATH,
                        help="page to open (default: the 28-layer GPU self-test)")
    parser.add_argument("--out", default=None, help="where to write the .webloc")
    parser.add_argument("--airdrop", action="store_true",
                        help="reveal the link file in Finder so you can AirDrop it")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    addresses = lan_addresses()
    if not addresses:
        print("No LAN address found — is Wi-Fi connected?", file=sys.stderr)
        return 1

    host = addresses[0]
    url = build_link(host, args.port, args.path)
    listening = port_open(host, args.port)
    out = Path(args.out) if args.out else Path.home() / "Desktop" / "Qwen Mesh.webloc"
    write_webloc(out, url)

    if args.json:
        print(json.dumps({"url": url, "listening": listening, "webloc": str(out),
                          "addresses": addresses}))
    else:
        print()
        print(f"  open on your phone:  {url}")
        print(f"  link file (AirDrop): {out}")
        if len(addresses) > 1:
            print(f"  other addresses:     {', '.join(addresses[1:])}")
        print()
        if not listening:
            print("  The server is not listening on that address yet. Start it with:")
            print(f"    python -m mesh.cli web --host 0.0.0.0 --port {args.port}")
            print("  (0.0.0.0 binds every interface; the default 127.0.0.1 is "
                  "reachable only from this Mac.)")
        else:
            print("  Server is reachable on the LAN.")
        print("  AirDrop the link file to a device, or type the address in Safari.")
        print("  The web UI has no password: use it on your own network.")

    if args.airdrop:
        subprocess.run(["open", "-R", str(out)], check=False)
    return 0 if listening else 2


if __name__ == "__main__":
    raise SystemExit(main())
