"""_moe_grouped (11-20 fix 1) == the old per-expert loop == row-by-row, on MPS."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mesh import qwen3 as Q  # noqa: E402
from mesh.shard import quantize_q4  # noqa: E402


def make(E=16, H=256, MI=128, k=4, seed=0):
    torch.manual_seed(seed)
    cfg = SimpleNamespace(experts=E, experts_per_tok=k, moe_intermediate=MI, hidden=H, norm_topk=True)
    def w4(o, i):
        p, s = quantize_q4((torch.randn(o, i) * 0.05).numpy())
        return Q.Int4Weight(torch.from_numpy(p), torch.from_numpy(s), "mps")
    w = {"router": (torch.randn(H, E) * 0.1).to("mps", torch.float16),
         "experts_fused": [(w4(2 * MI, H), w4(H, MI)) for _ in range(E)]}
    return cfg, w


@unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
class GroupedTest(unittest.TestCase):
    def test_matches_loop_and_rowwise(self):
        cfg, w = make()
        for n in (2, 3, 8, 16):
            y = (torch.randn(n, cfg.hidden) * 0.5).to("mps", torch.float16)
            probs = torch.softmax(Q._mm(y, w["router"]).float(), -1)
            top_p, top_i = torch.topk(probs, cfg.experts_per_tok, -1)
            top_p = top_p / top_p.sum(-1, keepdim=True)
            new = Q._moe_grouped(cfg, w, y, top_p, top_i).float()
            old = Q._moe_fused_loop(cfg, w, y, top_p, top_i).float()
            row = torch.cat([Q.moe_mlp(cfg, w, y[i:i + 1]) for i in range(n)]).float()
            scale = old.abs().max()
            self.assertLess(float((new - old).abs().max() / scale), 2e-3, n)
            self.assertLess(float((new - row).abs().max() / scale), 2e-3, n)
            self.assertTrue(torch.equal(Q.moe_mlp(cfg, w, y), Q._moe_grouped(cfg, w, y, top_p, top_i)))


if __name__ == "__main__":
    unittest.main()
