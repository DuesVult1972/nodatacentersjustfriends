"""Localise the "phones generate gibberish" bug.

Runs the host pipeline with only the Mac stage, then with the Mac split into two
in-process stages, and compares the generated text with a plain single-stage run.
If both are coherent, the bug is in the browser stage (prefill); if they are not,
it is in HostPipeline/Coordinator integration.
"""
import torch

from mesh.coordinator import Coordinator
from mesh.host import HostPipeline, LocalStage
from mesh.qwen3 import BlockRunner, load_blocks, load_config

MODEL = "models/Qwen3-0.6B"
PROMPT = "Name two primary colours."

cfg, _ = load_config(MODEL)
blocks = load_blocks(MODEL, cfg, 0, cfg.layers, dtype=torch.float32)


def run(stages):
    pipeline = HostPipeline(stages, cfg)
    coord = Coordinator(MODEL, pipeline, device="cpu", dtype=torch.float32)
    result = coord.generate(PROMPT, max_tokens=12, temperature=0.0)
    return result


single = run([LocalStage(BlockRunner(cfg, blocks, 0, device="cpu"), (0, cfg.layers))])
print("single stage :", repr(single.text))

split_runner = BlockRunner(cfg, blocks[:8], 0, device="cpu")
tail_runner = BlockRunner(cfg, blocks[8:], 8, device="cpu")
split = run([LocalStage(split_runner, (0, 8)), LocalStage(tail_runner, (8, cfg.layers))])
print("two stages   :", repr(split.text))
print("identical    :", single.text == split.text)
