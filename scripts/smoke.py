"""Dev smoke test: block math vs transformers."""
import numpy as np
import torch

from mesh.qwen3 import BlockRunner, load_blocks, load_config, load_edges
from mesh.reference import Reference

cfg, _ = load_config("models/Qwen3-0.6B")
ids = [785, 2847, 11, 1879]
ref = Reference("models/Qwen3-0.6B")
embed, norm, head = load_edges("models/Qwen3-0.6B", cfg)
blocks = load_blocks("models/Qwen3-0.6B", cfg, 0, cfg.layers)
runner = BlockRunner(cfg, blocks, 0, device="cpu")
x = embed[torch.tensor(ids)].float()
with torch.no_grad():
    ours = runner.forward("s", 0, x).numpy()
ref_logits, ref_hidden = ref.prefill(ids)
print("hidden", ours.shape, ref_hidden.shape)
print("max abs diff", float(np.abs(ours - ref_hidden).max()))
logits = ours @ head.float().t()
print("logit max abs diff", float(np.abs(logits - ref_logits).max()))
print("argmax ours", logits.argmax(-1).tolist())
print("argmax ref ", ref_logits.argmax(-1).tolist())
