"""Dev debug: compare one block at a time against transformers hidden states."""
import numpy as np
import torch

from mesh.qwen3 import BlockRunner, load_blocks, load_config, load_edges
from mesh.reference import Reference

cfg, _ = load_config("models/Qwen3-0.6B")
ids = [785, 2847, 11, 1879]
ref = Reference("models/Qwen3-0.6B")
embed, norm, head = load_edges("models/Qwen3-0.6B", cfg)
with torch.no_grad():
    out = ref.model(input_ids=torch.tensor([ids]), output_hidden_states=True)
states = [h[0].float().numpy() for h in out.hidden_states]
print("num hidden states", len(states))

x = embed[torch.tensor(ids)].float()
print("embedding diff", float(np.abs(x.numpy() - states[0]).max()))

blocks = load_blocks("models/Qwen3-0.6B", cfg, 0, 2)
runner = BlockRunner(cfg, blocks, 0, device="cpu")
with torch.no_grad():
    y = runner.forward("dbg", 0, x).numpy()
print("layer0+1 diff", float(np.abs(y - states[2]).max()))
print("ours sample", y[0, :6])
print("ref  sample", states[2][0, :6])

# single layer
runner1 = BlockRunner(cfg, blocks[:1], 0, device="cpu")
with torch.no_grad():
    y1 = runner1.forward("dbg2", 0, x).numpy()
print("layer0 diff", float(np.abs(y1 - states[1]).max()))
print("ours0", y1[0, :6])
print("ref0 ", states[1][0, :6])
print("scale ref/ours", float(np.abs(states[1]).max()), float(np.abs(y1).max()))
