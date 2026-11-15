"""Capacity planner arithmetic, using synthetic configs (no weights needed)."""
from __future__ import annotations

import unittest

from mesh.capacity import active_layer_bytes, layer_bytes, ms_per_layer, plan

DENSE = {"hidden_size": 5120, "num_attention_heads": 64, "num_key_value_heads": 8,
         "head_dim": 128, "intermediate_size": 25600, "num_hidden_layers": 64,
         "vocab_size": 151936, "_name": "dense-test"}

MOE = {"hidden_size": 4096, "num_attention_heads": 64, "num_key_value_heads": 4,
       "head_dim": 128, "intermediate_size": 12288, "num_hidden_layers": 94,
       "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 1536,
       "vocab_size": 151936, "_name": "moe-test"}

NODES = [{"name": "mac", "device": "mps", "memory_gb": 12, "weight": 2},
         {"name": "pc", "device": "cuda", "memory_gb": 22, "weight": 3}]


class CapacityTests(unittest.TestCase):
    def test_half_precision_halves_layer_bytes(self):
        self.assertEqual(layer_bytes(DENSE, "bfloat16") * 2, layer_bytes(DENSE, "float32"))

    def test_quantized_weights_are_smaller(self):
        self.assertLess(layer_bytes(DENSE, "int4"), layer_bytes(DENSE, "int8"))
        self.assertLess(layer_bytes(DENSE, "int8"), layer_bytes(DENSE, "bfloat16"))

    def test_moe_reads_only_active_experts(self):
        total = layer_bytes(MOE, "int4")
        active = active_layer_bytes(MOE, "int4")
        self.assertLess(active, total / 2, "8 of 128 experts should be far cheaper")
        self.assertGreater(active, total / 128, "but still more than a single expert")

    def test_time_grows_with_layer_size(self):
        small = dict(DENSE, hidden_size=1024, intermediate_size=3072,
                     num_attention_heads=16, num_key_value_heads=8)
        self.assertLess(ms_per_layer(small, "bfloat16", "mps"),
                        ms_per_layer(DENSE, "bfloat16", "mps"))

    def test_plan_reports_memory_and_fit(self):
        result = plan(dict(DENSE), [dict(n) for n in NODES], "bfloat16", rtt_ms=25.0)
        self.assertEqual(sum(p["layers"] for p in result["peers"]), DENSE["num_hidden_layers"])
        self.assertFalse(result["all_fit"], "32B in bf16 exceeds 12+22 GB usable")
        self.assertGreater(result["per_token_ms"], 1 * 25.0, "the hop costs 25 ms")
        quantised = plan(dict(DENSE), [dict(n) for n in NODES], "int4", rtt_ms=25.0)
        self.assertTrue(quantised["all_fit"], "int4 should fit the same two peers")

    def test_plan_fits_when_memory_allows(self):
        nodes = [{"name": "a", "device": "cuda", "memory_gb": 80, "weight": 1},
                 {"name": "b", "device": "cuda", "memory_gb": 80, "weight": 1}]
        result = plan(dict(MOE), nodes, "int4", rtt_ms=25.0)
        self.assertTrue(result["all_fit"], result)
        self.assertEqual(len(result["peers"]), 2)


if __name__ == "__main__":
    unittest.main()
