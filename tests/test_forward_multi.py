"""forward_multi (continuous batching) == forward() row by row, dense and MoE."""
import tempfile

import torch


def _check(hc_cls, model_cls, **kw):
    from mesh.qwen3 import BlockRunner, load_blocks, load_config
    torch.manual_seed(0)
    m = model_cls(hc_cls(**kw)).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    d = tempfile.mkdtemp()
    m.save_pretrained(d, safe_serialization=True)
    cfg, _ = load_config(d)
    blocks = load_blocks(d, cfg, 0, cfg.layers)
    a, b = BlockRunner(cfg, blocks, 0), BlockRunner(cfg, blocks, 0)
    lens = [5, 1, 9]                              # sessions at different positions
    xs = [torch.randn(L + 3, cfg.hidden) for L in lens]
    with torch.no_grad():
        for s, (L, x) in enumerate(zip(lens, xs)):   # same prompts in both runners
            a.forward(f"s{s}", 0, x[:L])
            b.forward(f"s{s}", 0, x[:L])
        for step in range(3):                     # 3 decode steps, all sessions batched
            rows = [x[L + step] for L, x in zip(lens, xs)]
            got = a.forward_multi([(f"s{s}", L + step) for s, L in enumerate(lens)],
                                  torch.stack(rows))
            want = torch.cat([b.forward(f"s{s}", L + step, r.unsqueeze(0))
                              for s, (L, r) in enumerate(zip(lens, rows))])
            err = float((got - want).abs().max())
            assert err < 1e-4, (step, err)


def test_dense():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    _check(Qwen3Config, Qwen3ForCausalLM, vocab_size=300, hidden_size=64, intermediate_size=128,
           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
           tie_word_embeddings=False)


def test_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    _check(Qwen3MoeConfig, Qwen3MoeForCausalLM, vocab_size=300, hidden_size=64,
           intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=2,
           num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=16,
           num_experts_per_tok=4, norm_topk_prob=True, mlp_only_layers=[],
           tie_word_embeddings=False)


if __name__ == "__main__":
    test_dense(); print("PASS forward_multi dense")
    test_moe(); print("PASS forward_multi moe")
