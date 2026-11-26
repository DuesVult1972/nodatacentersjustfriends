"""The host is a role, not a machine (Butch 11-26, Decision #184).

Every device dials ONE public address and redials by itself when the host goes away
(reloading if the code changed), keeping its saved layers. So whoever runs the
tunnel connector is the host, and moving the host = moving the connector + the
host's records. Devices need nothing.

    records   what a host has learned that a new host needs: device limits, device
              signatures, the invite code. Small files; a standby pulls them every
              few seconds through the public address (`GET /host/records`, invite code
              + host key), so nothing but the tunnel connects the two machines.
    handoff   `POST /host/handoff` (this machine only): stop taking new jobs, let the
              ones in progress finish (up to DRAIN_S), then report `handed_off`; the
              host's script then stops the host and its connector.
    standby   `mesh.cli standby`: keeps the records; takes over when the host is gone
              (handed off, or silent for SILENT_S) AND the tunnel shows no live
              connector. That second rule is the lock against two hosts at once: a
              frozen host still holds its connector, so the standby waits. The standby
              doesn't keep the model loaded while it waits (a friend's machine shouldn't
              hold GBs for nothing); it starts the host when it takes over.

Many hosts per region come after launch on the same pieces (11-21 hub vision).
"""
from __future__ import annotations

import base64
import hmac
import json
import os
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DRAIN_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_DRAIN_S", "120"))
SILENT_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_SILENT_S", "30"))
POLL_S = float(os.environ.get("NODATACENTERSJUSTFRIENDS_POLL_S", "5"))
HOME = Path.home() / ".nodatacentersjustfriends"


def run_dir() -> Path:
    return Path(os.environ.get("NODATACENTERSJUSTFRIENDS_RUN_DIR") or HOME / "online")


def record_paths() -> dict[str, Path]:
    """name -> where this machine keeps it (the same env overrides the host reads)."""
    return {
        "device_limits.json": Path(os.environ.get("NODATACENTERSJUSTFRIENDS_LIMITS")
                                   or HOME / "device_limits.json"),
        "device_signatures.jsonl": Path(os.environ.get("NODATACENTERSJUSTFRIENDS_SIGNATURES")
                                        or HOME / "device_signatures.jsonl"),
        "invite_token": run_dir() / "invite_token",
    }


def host_key() -> str:
    """The secret a standby shows to read the records (made once, copied to a standby
    machine at setup along with the tunnel's credentials)."""
    if os.environ.get("NODATACENTERSJUSTFRIENDS_HOST_KEY"):
        return os.environ["NODATACENTERSJUSTFRIENDS_HOST_KEY"]
    path = run_dir() / "host_key"
    try:
        return path.read_text().strip()
    except OSError:
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_urlsafe(24)
        old = os.umask(0o077)
        try:
            path.write_text(key)
        finally:
            os.umask(old)
        return key


def bundle() -> dict:
    out = {}
    for name, path in record_paths().items():
        try:
            out[name] = base64.b64encode(path.read_bytes()).decode()
        except OSError:
            pass
    return out


def restore(files: dict) -> list[str]:
    """Write a records bundle to this machine's paths (atomic per file)."""
    done = []
    for name, path in record_paths().items():
        if name not in files:
            continue
        data = base64.b64decode(files[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        old = os.umask(0o077)
        try:
            tmp.write_bytes(data)
        finally:
            os.umask(old)
        os.replace(tmp, path)
        done.append(name)
    return done


# -- the host side ------------------------------------------------------------
class Mover:
    """A host's handoff state: `moving` (no new jobs) then `handed_off` (safe to stop)."""

    def __init__(self, busy=lambda: 0):
        self.busy = busy              # jobs in progress (the job board's count)
        self.moving = False
        self.handed_off = False
        self.lock = threading.Lock()

    def start(self) -> bool:
        with self.lock:
            if self.moving:
                return False
            self.moving = True
        threading.Thread(target=self._drain, daemon=True).start()
        print(json.dumps({"event": "handoff_started", "in_progress": self.busy()}), flush=True)
        return True

    def _drain(self) -> None:
        end = time.time() + DRAIN_S
        while time.time() < end and self.busy() > 0:
            time.sleep(0.5)
        left = self.busy()
        self.handed_off = True
        print(json.dumps({"event": "handed_off", "unfinished": left}), flush=True)

    def status(self) -> dict:
        return {"moving": self.moving, "handed_off": self.handed_off}


def records_reply(handler, state) -> bool:
    """GET /host/records: the records for a standby that shows the host key."""
    key = handler.headers.get("X-NDC-Host-Key", "")
    if not key or not hmac.compare_digest(key.encode(), host_key().encode()):
        handler._send(403, b'{"error":"wrong host key"}', "application/json")
        return True
    from .host import code_version
    mover = getattr(state, "mover", None)
    body = {"files": bundle(), "code": code_version(), "at": time.time(),
            **(mover.status() if mover else {"moving": False, "handed_off": False})}
    handler._send(200, json.dumps(body).encode(), "application/json")
    return True


# -- the standby side -----------------------------------------------------------
def cloudflare_connected(tunnel: str) -> bool | None:
    """Does the tunnel have a live connector right now? None = can't tell (then the
    standby does NOT take over: never risk two hosts)."""
    try:
        out = subprocess.run(["cloudflared", "tunnel", "info", tunnel], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (out.stdout + out.stderr).lower()
    if "does not have any active connection" in text:
        return False
    if out.returncode == 0 and "connector id" in text:
        return True
    return None


class Standby:
    """Watches the host through the public address and takes over when it's gone.

    url        the public address (the same one devices use)
    token      the invite code (passes the public gate), key: the host key
    connected  () -> True/False/None: does the tunnel have a live connector
    take_over  () -> None: start this machine's host + connector
    """

    def __init__(self, url: str, token: str, key: str, connected, take_over,
                 poll_s: float = POLL_S, silent_s: float = SILENT_S, log=print):
        self.url, self.token, self.key = url.rstrip("/"), token, key
        self.connected, self.take_over = connected, take_over
        self.poll_s, self.silent_s = poll_s, silent_s
        self.log = log
        self.last_ok = 0.0
        self.handed_off = False
        self.code = ""
        self.pulls = 0

    def pull(self) -> bool:
        req = urllib.request.Request(self.url + "/host/records",
                                     headers={"X-NDC-Token": self.token, "X-NDC-Host-Key": self.key})
        try:
            ctx = None
            if self.url.startswith("https://127.") or self.url.startswith("https://localhost"):
                import ssl
                ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 403:
                raise RuntimeError("the host refused this standby's host key") from exc
            return False
        except (OSError, ValueError):
            return False
        names = restore(data.get("files") or {})
        if data.get("handed_off") and not self.handed_off:
            self.log(json.dumps({"event": "standby_saw_handoff"}))
        self.handed_off = bool(data.get("handed_off"))
        self.code = data.get("code", "")
        self.last_ok = time.time()
        self.pulls += 1
        if self.pulls == 1:
            self.log(json.dumps({"event": "standby_records", "files": names, "host_code": self.code}))
        if self.token and "invite_token" in names:
            try:
                self.token = record_paths()["invite_token"].read_text().strip() or self.token
            except OSError:
                pass
        return True

    def should_take_over(self, now: float) -> str:
        """'' = not now; else why. Needs the host gone AND no live connector."""
        if self.last_ok == 0.0:
            return ""                       # never saw the host: don't guess
        gone = "handed off" if self.handed_off else (
            f"silent {now - self.last_ok:.0f} s" if now - self.last_ok >= self.silent_s else "")
        if not gone:
            return ""
        live = self.connected()
        if live is None or live:
            if int(now) % 30 < self.poll_s:
                self.log(json.dumps({"event": "standby_waits", "host": gone,
                                     "connector": "unknown" if live is None else "still live"}))
            return ""
        return gone

    def run(self, stop: threading.Event | None = None) -> str:
        stop = stop or threading.Event()
        while not stop.is_set():
            self.pull()
            why = self.should_take_over(time.time())
            if why:
                self.log(json.dumps({"event": "standby_takes_over", "why": why,
                                     "records_age_s": round(time.time() - self.last_ok, 1)}))
                self.take_over()
                return why
            stop.wait(self.poll_s)
        return ""
