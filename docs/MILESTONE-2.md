# Milestone 2 — a chat that survives

Milestone 1 ended with: two iPhones and a MacBook generate one answer together
(`"Two primary colours are **red** and **blue**."`, 22 tok/s, cosine 1.000000
against torch). This milestone is about making that usable rather than impressive.

## What we learned the hard way

**A backgrounded phone tab stops computing.** iOS suspends it, so any prompt that
arrives while the user is looking at the Mac's chat page stalls that stage. The host
used to hang forever waiting; now it fails with a named cause:

```
[error: phone-a did not answer request 11 within 60s. A backgrounded browser tab has
 its GPU work throttled - bring that tab to the foreground.]
```

Consequences that shape the design:

* A device that runs layers must stay in the foreground, screen on. The worker page
  now requests a **screen wake lock** and re-acquires it on every visibility change.
* The prompt must come from something that is *not* one of the workers — the Mac's
  browser, or a third device. That is forced by the platform, not a design choice.
* Waiting is normal: a phone that is picked up again resumes. Timeouts exist to
  surface a dead device, not to punish a slow one.

## Done when

1. **Ten consecutive prompts** on one connection, all correct, no reloads, with the
   worker tabs in the foreground the whole time.
2. **A device drops and rejoins** mid-conversation and the next prompt still works:
   KV rebuilt from the conversation prefix, exactly as the TCP failover path does.
3. **The Mac stage runs on the GPU** — it is CPU fp32 today at ~47 ms per token for
   20 of 28 layers, which is most of the latency.
4. **A stopped device produces a clear error in under 5 seconds** (a TCP-style
   liveness probe), never a hang and never a wrong answer.
5. **Numbers recorded**: per-device ms, tok/s, and the accepted layer split, in
   `evidence/` and the status doc.

## Order of work

| step | why | state |
|---|---|---|
| request ids on every frame, replies echo them | a late reply must never be read as the answer to the next request | **done** |
| bounded waits with an actionable message | a stall must be a diagnosis, not a freeze | **done** |
| screen wake lock on the worker page | keeps the device from being suspended mid-session | **done** |
| liveness probe (stats round-trip) before each prompt | turns "no answer" into "device gone" in seconds | **done** |
| Mac stage on MPS | removes ~40 ms/token | **done** (device now reported in the host log) |
| per-stage `reset` epoch so a rejoin cannot inherit stale KV | correctness after a reload | next |
| trace prompt 2: count emitted tokens, log the first argmax | right now it returns an empty body, which is neither success nor a diagnosed failure | **in progress** |
| conversation history in the UI, one prompt at a time | it is a chat, not a REPL | next |
| reconnect: rebuild KV from the token prefix | survives a phone locking itself | after that |

## Open bug: the second prompt's prefill reply never arrives

Evidence chain (reproducible with two headless workers):

* prompt 1: both stages answer, text streams, `chat_done` logged
* prompt 2: `stats` and `reset` reach both stages and are acked
* the host sends `forward #10` (16 rows, 64 KB) to stage 1
* the page logs `<- forward #10` and `forward #10 done in 46.2 ms`
* **no reply frame with id 10 ever reaches the host** — not in 30 s, not later
* the page's own error channel (`/diag/report`, a separate HTTP path) reports nothing,
  so the browser believes `ws.send` succeeded

**Nailed further with the 1.7B model:** the same failure happens on the *first*
prompt, because its prefill reply is 131 KB instead of 65 KB. The page reports
`buffered=0->131138` and it never drains — the browser queued the bytes and the host
never read them. Framing itself is fine: `scripts/ws_large_frame.py` round-trips
1 MB frames over a plain socket. So the defect is specific to the connection wrapped
by `ThreadingHTTPServer`.

Attempted and **reverted**: reading through an unbuffered `rfile` (broke everything),
and `read1()` through the buffered `rfile` (still lost the reply). The 0.6B path was
restored to a working state before stopping.

The structural fix to try next: stop upgrading inside `BaseHTTPRequestHandler`. Accept
on a raw socket, peek the first line, and route `/ws` connections to the WebSocket
loop directly — no `rfile`, no buffered reader, no mixing of streams. Keep the HTTP
routes on the existing server.

Older experiments, in order:

1. Have the page send a tiny `stats` frame immediately after the forward reply. If
   the stats arrives, the loss is specific to the large (64 KB) reply frame.
2. Log `ws.bufferedAmount` and `readyState` right before and after `ws.send`.
3. Capture the browser's `console` over CDP during the second prompt (the page log
   only shows what `say()` renders).

## Verified so far

* one prompt, streamed, through `phone-a (0:4) → phone-b (4:8) → mac (8:28)`
* second prompt now reports *why* it cannot proceed instead of hanging
* full-model parity at 1 and 2 rows, cosine 1.000000
