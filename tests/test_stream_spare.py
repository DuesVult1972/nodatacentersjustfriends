"""Two guesses in flight (spare lane) must give exactly the plain greedy answer.

Fake chain: every stage keeps position-indexed memory per session and stamps a
checksum of everything it remembers into the output; the "model" picks the next
word from those checksums and returns junk if any stage disagrees -- so a fork
that copied the wrong memory, or a lane switch that kept stale state, changes
the answer. The fake drafter is right ~60% of the time, 2nd choice ~25%.
"""
from __future__ import annotations

import hashlib
import random

import torch

from mesh.stream import generate_stream

V, S = 64, 3
H = V + S


def h(seq) -> int:
    return int(hashlib.md5(str(list(seq)).encode()).hexdigest()[:8], 16)


def true_next(prefix) -> int:
    return h(prefix) % (V - 2) + 1


class FakeRunner:
    def __init__(self, idx, delay=0.0):
        self.idx, self.kv, self.delay = idx, {}, delay

    def session_positions(self, s):
        m = self.kv.get(s, {})
        n = 0
        while n in m:
            n += 1
        return n

    def truncate(self, s, keep):
        m = self.kv.setdefault(s, {})
        for p in [p for p in m if p >= keep]:
            del m[p]

    def fork(self, src, dst, keep):
        self.kv[dst] = {p: t for p, t in self.kv.get(src, {}).items() if p < keep}

    def reset(self, s):
        self.kv.pop(s, None)

    def forward(self, s, pos, x):
        import time
        if self.delay:
            time.sleep(self.delay * (1 + random.random()))
        m = self.kv.setdefault(s, {})
        out = x.clone()
        for r in range(x.shape[0]):
            m[pos + r] = int(x[r, :V].argmax())
            prefix = [m.get(p, -1) for p in range(pos + r + 1)]
            out[r, V + self.idx] = float(h(prefix) % 100000)
        return out


class FakeStage:
    def __init__(self, idx, delay):
        self.runner = FakeRunner(idx, delay)
        self.name = f"s{idx}"

    def fork(self, src, dst, keep):
        self.runner.fork(src, dst, keep)

    def reset(self, s):
        self.runner.reset(s)


class FakePipeline:
    def __init__(self, stages):
        self.stages = stages

    def reset(self, s):
        for st in self.stages:
            st.reset(s)


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


class FakeCoord:
    def __init__(self, delay=0.0):
        self.pipeline = FakePipeline([FakeStage(i, delay) for i in range(S)])
        self.embed = torch.zeros(V, H)
        self.embed[torch.arange(V), torch.arange(V)] = 1.0
        self.dtype, self.device = torch.float32, "cpu"
        self.eos_ids = set()
        self.tokenizer = Tok()
        self.table = {}                       # checksum -> prefix, filled by the reference

    def logits(self, x):
        checks = {int(v) for v in x[V:].tolist()}
        out = torch.zeros(V)
        if len(checks) != 1:                  # stages disagree: memory is wrong
            out[0] = 1.0
            return out
        prefix = self.table.get(checks.pop())
        out[0 if prefix is None else true_next(prefix)] = 1.0
        return out


class FakeDrafter:
    def __init__(self, seed=7):
        self.kv, self.rng = {}, random.Random(seed)

    def feed(self, s, start, tokens):
        m = self.kv.setdefault(s, [])
        del m[start:]
        m.extend(tokens)
        nxt = true_next(m)
        r = h(m + [999]) % 20
        lg = torch.full((V,), -10.0)
        wrong = (nxt % (V - 2)) + 1
        if r < 12:                            # right, sometimes unsure
            lg[nxt], lg[wrong] = (5.0, 4.5) if r < 4 else (9.0, 1.0)
        elif r < 17:                          # 2nd choice right
            lg[wrong], lg[nxt] = 5.0, 4.6
        else:                                 # both wrong
            lg[wrong], lg[(wrong % (V - 2)) + 1] = 5.0, 4.0
        return lg

    def fork(self, src, dst, keep):
        self.kv[dst] = list(self.kv.get(src, []))[:keep]

    def reset(self, s):
        self.kv.pop(s, None)


def reference(prompt, n):
    seq = list(prompt)
    for _ in range(n):
        seq.append(true_next(seq))
    return seq


def run(spare, delay=0.0, window=6, spare_window=3, n=60, seed=0):
    random.seed(seed)
    prompt = [5, 9, 13, 2, 7]
    ref = reference(prompt, n + 1)
    coord = FakeCoord(delay)
    for i in range(1, len(ref) + 1):          # checksum of a correct prefix -> that prefix
        coord.table[h(ref[:i]) % 100000] = ref[:i]
    out = generate_stream(coord, FakeDrafter(), prompt, max_tokens=n, window=window,
                          lookup=False, spare=spare, spare_window=spare_window,
                          fork_conf=0.8)
    assert "error" not in out, out.get("error")
    return out, ref[:len(out["tokens"])]


def test_plain_stream_exact():
    out, ref = run(False)
    assert out["tokens"] == ref


def test_spare_exact_and_used():
    for seed in range(3):
        for delay in (0.0, 0.002):
            out, ref = run(True, delay=delay, seed=seed)
            assert out["tokens"] == ref, (seed, delay, out["stats"])
            assert out["stats"].get("forks", 0) > 0
    assert out["stats"].get("spare_hit", 0) > 0, out["stats"]


def test_spare_windows():
    for w, sw in ((2, 1), (4, 2), (8, 5)):
        out, ref = run(True, delay=0.001, window=w, spare_window=sw)
        assert out["tokens"] == ref, (w, sw, out["stats"])


if __name__ == "__main__":
    for f in (test_plain_stream_exact, test_spare_exact_and_used, test_spare_windows):
        f()
        print("PASS", f.__name__)
    o, _ = run(True, delay=0.002)
    print(o["stats"])
