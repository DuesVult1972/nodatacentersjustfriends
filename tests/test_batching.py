"""Batched decode (11-25): single-row calls from answers decoding at once are merged
into one forward_multi per stage; every answer gets exactly the rows it would get
alone, and fewer trips are made."""
import threading
import time
import unittest

import torch

from mesh.host import HostPipeline


class FakeStage:
    """Adds (layer id + position) and keeps a per-session position check, like a KV cache."""

    def __init__(self, k):
        self.k = k
        self.layers = (k, k + 1)
        self.pos = {}
        self.frames = 0
        self.multi_frames = 0
        self.lock = threading.Lock()

    def _one(self, session, start, row):
        have = self.pos.get(session, 0)
        assert have == start, f"{session}: cache {have}, got {start}"
        self.pos[session] = start + row.shape[0]
        return row + self.k + start

    def forward(self, session, start, x):
        with self.lock:
            time.sleep(0.002)            # a real device takes time per step (groups form behind it)
            self.frames += 1
            return torch.cat([self._one(session, start + i, x[i:i + 1]) for i in range(x.shape[0])], 0)

    def forward_multi(self, items, x):
        with self.lock:
            time.sleep(0.002)
            self.frames += 1
            self.multi_frames += 1
            assert len({s for s, _ in items}) == len(items)
            return torch.cat([self._one(s, p, x[i:i + 1]) for i, (s, p) in enumerate(items)], 0)

    def reset(self, session):
        self.pos.pop(session, None)


def run(batching, answers=6, words=20):
    stages = [FakeStage(1), FakeStage(10), FakeStage(100)]
    pipe = HostPipeline(stages)
    pipe.batching = batching
    results = {}

    def answer(i):
        s = f"s{i}"
        x = torch.full((3, 4), float(i))
        pipe.forward(s, 0, x)                      # prefill (3 rows) goes straight through
        pipe.decoding(True)
        try:
            out = []
            for w in range(words):
                y = pipe.forward(s, 3 + w, torch.full((1, 4), float(i * 1000 + w)))
                out.append(y[0, 0].item())
            results[i] = out
        finally:
            pipe.decoding(False)
    ts = [threading.Thread(target=answer, args=(i,)) for i in range(answers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    return results, stages, pipe


class BatchingTest(unittest.TestCase):
    def test_same_answers_fewer_trips(self):
        plain, s_plain, _ = run(False)
        batched, s_batch, pipe = run(True)
        self.assertEqual(plain, batched)
        self.assertEqual(len(batched), 6)
        # 6 answers x 20 words = 120 rows per stage; batched must use far fewer frames
        self.assertLess(s_batch[0].frames, s_plain[0].frames * 0.7)
        self.assertGreater(s_batch[0].multi_frames, 0)
        st = pipe.batch_stats()
        self.assertGreaterEqual(st["rows_per_trip"], 1.5)   # 6 answers / 3 stages = groups of ~2

    def test_error_reaches_every_answer(self):
        class Boom(FakeStage):
            def forward_multi(self, items, x):
                raise ConnectionError("device gone")

            def forward(self, session, start, x):
                raise ConnectionError("device gone")
        pipe = HostPipeline([FakeStage(1), Boom(2)])
        pipe.batching = True
        errs = []

        def answer(i):
            pipe.decoding(True)
            try:
                pipe.forward(f"s{i}", 0, torch.zeros(1, 4))
            except ConnectionError as e:
                errs.append(str(e))
            except AssertionError:
                errs.append("assert")
            finally:
                pipe.decoding(False)
        ts = [threading.Thread(target=answer, args=(i,)) for i in range(4)]
        [t.start() for t in ts]
        [t.join(10) for t in ts]
        self.assertEqual(len(errs), 4)


if __name__ == "__main__":
    unittest.main()
