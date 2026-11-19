"""Our Qwen3-MoE forward == Hugging Face's on a tiny random model of the same design."""
import tempfile

import torch


def test_moe_matches_hf():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from mesh.qwen3 import BlockRunner, load_blocks, load_config, load_edges, rms_norm

    torch.manual_seed(0)
    hc = Qwen3MoeConfig(vocab_size=300, hidden_size=64, intermediate_size=128,
                        moe_intermediate_size=32, num_hidden_layers=3, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=16, num_experts=16,
                        num_experts_per_tok=4, norm_topk_prob=True, decoder_sparse_step=1,
                        mlp_only_layers=[], tie_word_embeddings=False, rope_theta=10000.0,
                        max_position_embeddings=256)
    model = Qwen3MoeForCausalLM(hc).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    d = tempfile.mkdtemp()
    model.save_pretrained(d, safe_serialization=True)
    ids = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        ref = model(ids).logits[0]
        cfg, _ = load_config(d)
        assert cfg.experts == 16 and cfg.experts_per_tok == 4
        blocks = load_blocks(d, cfg, 0, cfg.layers)
        embed, norm, head = load_edges(d, cfg)
        r = BlockRunner(cfg, blocks, 0)
        # prompt in two pieces: exercises the KV cache too
        h1 = r.forward("s", 0, embed[ids[0, :7]])
        h2 = r.forward("s", 7, embed[ids[0, 7:]])
        mine = torch.nn.functional.linear(rms_norm(torch.cat([h1, h2]), norm, cfg.eps), head)
    err = float((mine - ref).abs().max())
    assert err < 1e-4, err
    assert bool((mine.argmax(-1) == ref.argmax(-1)).all())


if __name__ == "__main__":
    test_moe_matches_hf()
    print("PASS moe matches HF")
