"""Command line entry point: `python -m mesh.cli host ...` runs the host (scripts/host.sh)."""
from __future__ import annotations

import argparse
import json


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mesh", description="Nodatacentersjustfriends host")
    sub = parser.add_subparsers(dest="command", required=True)

    host = sub.add_parser("host", help="serve a browser worker page over WebSocket")
    host.add_argument("--model", default="models/Qwen3-0.6B")
    host.add_argument("--token", default=None)
    host.add_argument("--host", default="0.0.0.0")
    host.add_argument("--port", type=int, default=8770)
    host.add_argument("--tls", action="store_true")
    host.add_argument("--workers", type=int, default=1,
                      help="how many browser workers to wait for (--plan auto: the minimum; more may join)")
    host.add_argument("--plan", choices=["auto", "throughput"], default="auto",
                      help="auto: place layers to minimise time per token; throughput: "
                           "minimise the slowest stage (several chats at once)")
    host.add_argument("--desktop-budget-mb", type=int, default=0,
                      help="MB of layers a laptop/desktop browser worker may hold "
                           "(default 1500; ~2500 suits an 8 GB Mac)")
    host.add_argument("--budget", action="append", default=[], metavar="KIND=MB",
                      help="memory limit for one kind of device, e.g. ios=600 ios-webgl=200 "
                           "desktop-webgl=600 (kinds: ios, ios-webgl, ios-cpu, desktop, "
                           "desktop-webgl, desktop-cpu); repeatable")
    host.add_argument("--grace", type=float, default=30.0,
                      help="--plan auto: seconds a dropped device keeps its seat before "
                           "a standby takes it or the host re-plans")
    host.add_argument("--settle", type=float, default=3.0,
                      help="--plan auto: wait this long after the last device joins before planning")
    host.add_argument("--load-idle", type=float, default=45.0,
                      help="--plan auto: a device silent this long while loading is dropped")
    host.add_argument("--mac-int8", action="store_true",
                      help="layers beyond what fits in float16 are kept as int8 (half the "
                           "memory, ~2x slower each); the rest stay float16")
    host.add_argument("--draft-model", default="",
                      help="small model of the same family for streaming speculation "
                           "(e.g. models/Qwen3-0.6B); chats with mode=stream use it")
    host.add_argument("--light", default="",
                      help="small model for Light mode on the friends page "
                           "(e.g. models/Qwen3-1.7B, ~1.5 GB on the Mac, 4-bit)")
    host.add_argument("--bits", type=int, choices=[8, 4], default=8,
                      help="device slices: 8 = int8 (default), 4 = Q4 (64-weight groups), "
                           "half the memory; needed for models like Qwen3-14B")
    host.add_argument("--mac-max-layers", type=int, default=0,
                      help="cap on layers this Mac runs under --plan auto (0 = by memory)")
    host.set_defaults(func=None)

    sb = sub.add_parser("standby", help="keep a copy of the host's records and take over "
                                        "when the host is gone (Decision #184)")
    sb.add_argument("--url", required=True, help="the public address devices use")
    sb.add_argument("--token", default="", help="invite code (default: the copied invite_token)")
    sb.add_argument("--key", default="", help="host key (default: the copied host_key)")
    sb.add_argument("--tunnel", default="", help="Cloudflare tunnel name: its live connectors decide")
    sb.add_argument("--front", default="", help="simulator: file naming the port the stand-in tunnel serves")
    sb.add_argument("--start", required=True, help="command that starts this machine's host + connector")

    args = parser.parse_args(argv)
    if args.command == "host":
        import secrets as _secrets

        from .host import serve_host

        if args.draft_model:
            import os as _os
            _os.environ["NODATACENTERSJUSTFRIENDS_DRAFT"] = args.draft_model
        if args.light:
            import os as _os
            _os.environ["NODATACENTERSJUSTFRIENDS_LIGHT"] = args.light
        return serve_host(args.model, args.token or _secrets.token_urlsafe(16),
                          args.host, args.port, args.tls, workers=args.workers,
                          plan=args.plan, mac_max_layers=args.mac_max_layers,
                          desktop_budget_mb=args.desktop_budget_mb,
                          budgets={k: int(v) for k, v in (b.split("=", 1) for b in args.budget)},
                          grace=args.grace, settle=args.settle, load_idle=args.load_idle,
                          mac_int8=args.mac_int8, bits=args.bits)
    if args.command == "standby":
        return _standby(args)
    return 2


def _standby(args) -> int:
    import os
    import subprocess

    from . import hostswitch as hs

    token = args.token or (hs.record_paths()["invite_token"].read_text().strip()
                           if hs.record_paths()["invite_token"].exists() else "")
    key = args.key or hs.host_key()
    if args.tunnel:
        connected = lambda: hs.cloudflare_connected(args.tunnel)          # noqa: E731
    elif args.front:
        def connected():
            # the stand-in tunnel's file says "port pid": the connector lives as long as
            # that host's launcher does (like cloudflared beside go_online.sh: a frozen
            # host keeps its connector, a dead one takes it down)
            try:
                pid = int(open(args.front).read().split()[1])
            except (OSError, ValueError, IndexError):
                return None
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False
            except OSError:
                return True
    else:
        raise SystemExit("standby needs --tunnel (real) or --front (simulator)")
    print(json.dumps({"event": "standby_watching", "url": args.url}), flush=True)
    sb = hs.Standby(args.url, token, key, connected,
                    lambda: subprocess.run(args.start, shell=True, check=False),
                    log=lambda m: print(m, flush=True))
    sb.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
