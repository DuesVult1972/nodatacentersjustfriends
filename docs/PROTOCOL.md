# Mesh protocol v1

Transport: TCP, one connection per coordinator→worker pair. Every frame is:

```
uint32 big-endian | uint32 big-endian | json | blob
     json length        blob length
```

The JSON object carries control fields; the blob carries activations as raw
little-endian float32 (`n * hidden * 4` bytes). A 1024-wide activation costs
4 KB instead of ~18 KB of JSON numbers.

## Handshake

```json
{"op":"hello","proto":1,"token":"<32-byte secret>","role":"coordinator"}
```
A worker may host shards of several models (`mesh.worker --share id=/path:0:13`);
its identity then lists them:

```json
{"ok":true,"worker":{"name":"pod-node","models":{"qwen3-0.6b":{"layers":[0,13]},
 "llama-3.1-70b":{"layers":[40,53]}}, ...}}
```

Every later frame carries `"model":"<id>"`. A missing id means "the worker's only
model"; an unknown id returns `code=unknown_model` and never executes anything.
Reply:
```json
{"ok":true,"worker":{"name":"iphone","layers":[13,21],"layer_count":8,
 "device":"apple-metal","dtype":"float32","max_context":4096,
 "max_sessions":8,"transport":"tcp","gpu":"Apple M3"}}
```

`proto` must equal 1. A wrong token returns
`{"ok":false,"error":"unauthorized","code":"unauthorized"}` and the worker keeps
the connection open but rejects every later frame the same way.

## Forward

```json
{"op":"forward","session":"<uuid hex>","start":42,"n":3,"token":"<secret>",
 "model":"qwen3-0.6b","dtype":"f4","hidden":1024}
```
blob = `n` rows × `hidden` float32 activations.

Reply header:
```json
{"ok":true,"start":42,"n":3,"layers":[13,21],"ms":11.7,"worker":"iphone"}
```
blob = the activations produced by this worker's layer range.

Rules enforced by every worker:

* `start` must equal the number of positions already cached for `session`
  (contiguous KV), otherwise `{"error":"KV position mismatch ..."}`.
* `start + n <= max_context` (4096).
* blob length must be exactly `n * hidden * 4`.
* every value must be finite.
* a session id is bound to the first connection that uses it; another connection
  gets `code=session_conflict`.
* the number of live sessions per worker is capped (`max_sessions`, default 8).

## Reset / stats / bye

```json
{"op":"reset","session":"<id>","token":"..."}          -> {"ok":true}
{"op":"truncate","session":"<id>","keep":17,"token":"..."} -> {"ok":true,"positions":17}
{"op":"stats","session":"-","token":"..."}     -> {"ok":true,"stats":{...}}
{"op":"bye","session":"-","token":"..."}
```

`stats` includes `layers`, `layer_count`, `layers_executed` (block invocations),
`layer_tokens` (layer × token work units), `tokens_processed`, `active_sessions`,
`dtype`, `device` and `gpu`, so a coordinator can prove which peer did what.

## Error codes

| code | meaning |
|---|---|
| `unauthorized` | bad or missing token |
| `bad_proto` | protocol version mismatch |
| `bad_request` | malformed session id, start/n, blob length, non-finite input |
| `session_conflict` | session already owned by another connection |
| `unknown_model` | this worker does not host the requested model id |
| `execution_error` | the block runner raised; the session's KV was cleared |
| `error` | anything else |

## Security properties and gaps

Present:
* shared-secret authentication on every frame, compared in constant time
  (`hmac.compare_digest` / manual constant-time loop in Swift);
* session ownership and isolation, so one peer cannot advance another's cache;
* bounded frame sizes and strict validation before any tensor work;
* optional TLS (`--tls-cert/--tls-key` on the Python worker) — the Swift worker
  does not terminate TLS yet.

Gap, deliberately documented rather than hidden: without TLS the bearer token
and all activations cross the LAN in plaintext. A worker can also see the
activations it is asked to transform, which leaks information about the prompt;
encryption does not change that. Threat model: trusted LAN, peers you chose to
pair with. Do not expose these ports to the internet.

## Why one activation per hop

The coordinator sends a single activation tensor per stage per token. No tensor
names, no per-matmul instruction stream from a remote peer: each worker owns its
layer range and its KV cache, and only exchanges the residual stream. This is the
minimum authority a worker needs, and it is what makes remote workers possible
without giving them the session.
