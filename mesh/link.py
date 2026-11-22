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


def https_open(host: str, port: int, timeout: float = 2.0) -> bool:
    """True if the port speaks TLS (the self-signed cert is expected)."""
    import ssl

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection((host, port), timeout=timeout) as raw:
            with context.wrap_socket(raw, server_hostname=host) as tls:
                return tls.version() is not None
    except OSError:
        return False


def stable_name() -> str | None:
    """This Mac's Bonjour name (e.g. butch-mac.local), if it has one."""
    try:
        name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True,
                              text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{name}.local" if name else None


def airdrop(path: Path) -> None:
    """Open the macOS AirDrop picker with this file; fall back to Finder."""
    script = (
        "ObjC.import('AppKit');"
        f"var url = $.NSURL.fileURLWithPath({json.dumps(str(path))});"
        "var svc = $.NSSharingService.sharingServiceNamed($.NSSharingServiceNameSendViaAirDrop);"
        "if (svc.canPerformWithItems([url])) { svc.performWithItems([url]);"
        " $.NSRunLoop.currentRunLoop.runUntilDate($.NSDate.dateWithTimeIntervalSinceNow(120));"
        " 'shown' } else { 'unavailable' }"
    )
    try:
        proc = subprocess.Popen(["osascript", "-l", "JavaScript", "-e", script],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc.wait(timeout=2)
            failed = proc.returncode != 0
        except subprocess.TimeoutExpired:
            failed = False            # still running: the picker is open
    except OSError:
        failed = True
    if failed:
        subprocess.run(["open", "-R", str(path)], check=False)


def write_webloc(path: Path, url: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        plistlib.dump({"URL": url}, handle)
    return path


def build_link(host: str, port: int, path: str = DEFAULT_PATH,
               scheme: str = "http") -> str:
    if not path.startswith("/"):
        path = "/" + path
    return f"{scheme}://{host}:{port}{path}"


def _worker_link(args) -> int:
    """Build the link for a running `mesh host` (it writes host.json)."""
    import json

    info_path = Path("host.json")
    if not info_path.exists():
        print("No host.json — start the host first:\n"
              "  python -m mesh.cli host --tls --check", file=sys.stderr)
        return 1
    info = json.loads(info_path.read_text())
    url = info.get("url")
    if not url:
        print("host.json has no url", file=sys.stderr)
        return 1
    host = url.split("//")[1].split("/")[0].split(":")[0]
    port = int(url.rsplit(":", 1)[1].split("/")[0])
    # Prefer the Mac's Bonjour name: the router can hand the Mac a new IP
    # overnight (it did, .110 -> .106) and a link built on the IP goes dead.
    name = stable_name()
    if name and port_open(name, port):
        url = url.replace(f"//{host}:", f"//{name}:", 1)
        host = name
    listening = port_open(host, port)
    out = Path(args.out) if args.out else Path.home() / "Desktop" / "Nodatacentersjustfriends Worker.webloc"
    write_webloc(out, url)
    if args.json:
        print(json.dumps({"url": url, "listening": listening, "webloc": str(out),
                          "layers": info.get("layers")}))
    else:
        print()
        print(f"  worker page:         {url}")
        print(f"  link file (AirDrop): {out}")
        print(f"  layers this device runs: {info.get('layers')}")
        print()
        if listening:
            print("  Host is running.")
        else:
            print("  The host is NOT listening — start it with:")
            print("    python -m mesh.cli host --tls --check")
        print("  Open the link on the device, press 'Start contributing', and accept")
        print("  the certificate warning once. Keep the tab in the foreground.")
    if args.airdrop:
        airdrop(out)
    return 0 if listening else 2


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Make a link for a phone or tablet")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--worker", action="store_true",
                        help="link to the /worker page of a running `mesh host`")
    parser.add_argument("--path", default=DEFAULT_PATH,
                        help="page to open (default: the 28-layer GPU self-test)")
    parser.add_argument("--out", default=None, help="where to write the .webloc")
    parser.add_argument("--airdrop", action="store_true",
                        help="reveal the link file in Finder so you can AirDrop it")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--https", dest="https", action="store_true", default=None,
                        help="force an https:// link")
    parser.add_argument("--no-https", dest="https", action="store_false",
                        help="force an http:// link")
    args = parser.parse_args(argv)

    if args.worker:
        return _worker_link(args)

    addresses = lan_addresses()
    if not addresses:
        print("No LAN address found — is Wi-Fi connected?", file=sys.stderr)
        return 1

    host = addresses[0]
    # WebGPU needs a secure context, so prefer HTTPS when the server speaks TLS.
    secure = args.https if args.https is not None else https_open(host, args.port)
    scheme = "https" if secure else "http"
    url = build_link(host, args.port, args.path, scheme)
    listening = port_open(host, args.port)
    # When TLS is on, a plain-HTTP /diag sits on port+1 so a device can prove the
    # network works before dealing with the certificate warning.
    check_url = None
    if scheme == "https" and port_open(host, args.port + 1):
        check_url = f"http://{host}:{args.port + 1}/diag"
    out = Path(args.out) if args.out else Path.home() / "Desktop" / "Nodatacentersjustfriends.webloc"
    write_webloc(out, url)

    if args.json:
        print(json.dumps({"url": url, "listening": listening, "webloc": str(out),
                          "addresses": addresses, "check_url": check_url}))
    else:
        print()
        print(f"  open on your phone:  {url}")
        if check_url:
            print(f"  if that won't load:  {check_url}   (plain HTTP, reachability only)")
        print(f"  link file (AirDrop): {out}")
        if len(addresses) > 1:
            print(f"  other addresses:     {', '.join(addresses[1:])}")
        print()
        if scheme == "https":
            print("  Safari will warn about the certificate: tap Show Details, then")
            print("  'visit this website'. That is what makes it a secure context,")
            print("  which WebGPU requires.")
        if not listening:
            print("  The server is not listening on that address yet. Start it with:")
            print(f"    python -m mesh.cli web --host 0.0.0.0 --port {args.port} --tls")
            print("  (0.0.0.0 binds every interface; the default 127.0.0.1 is "
                  "reachable only from this Mac.)")
        else:
            print("  Server is reachable on the LAN.")
        print("  AirDrop the link file to a device, or type the address in Safari.")
        print("  The web UI has no password: use it on your own network.")

    if args.airdrop:
        airdrop(out)
    return 0 if listening else 2


if __name__ == "__main__":
    raise SystemExit(main())
