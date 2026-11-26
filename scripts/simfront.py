#!/usr/bin/env python3
"""Stand-in for the Cloudflare tunnel in the simulator (host switch, Decision #184).

Listens on one port (the "public address") and passes every connection, byte for
byte, to whichever host port the control file names right now: like a tunnel whose
connector moved to another machine. A connection to a dead host is closed, as the
real tunnel answers 502/530 and pages redial.

    python scripts/simfront.py LISTEN_PORT CONTROL_FILE
"""
import asyncio
import sys

LISTEN, CONTROL = int(sys.argv[1]), sys.argv[2]


async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:  # noqa: BLE001
            pass


async def serve(cr, cw):
    try:
        port = int(open(CONTROL).read().split()[0])   # 'port pid'
        hr, hw = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 5)
    except (OSError, ValueError, asyncio.TimeoutError):
        cw.close()
        return
    await asyncio.gather(pipe(cr, hw), pipe(hr, cw))


async def main():
    srv = await asyncio.start_server(serve, "127.0.0.1", LISTEN)
    async with srv:
        await srv.serve_forever()

asyncio.run(main())
