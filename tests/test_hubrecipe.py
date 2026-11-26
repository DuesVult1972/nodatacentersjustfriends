"""Layers built from Hugging Face's copy are byte for byte the host's (11-26)."""
import json
import unittest
from pathlib import Path

from mesh import hubrecipe as H

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-30B-A3B-2507-AWQ"


@unittest.skipUnless((MODEL / "config.json").exists(), "30B checkpoint not on this machine")
class HubRecipeTest(unittest.TestCase):
    def test_layers_match_host_checksums(self):
        heads = H._headers(MODEL)
        checked = 0
        for layer in (0, 13, 29):         # 13 and 29 span two files
            man = ROOT / "shards" / f"{MODEL.name}.q4.{layer}-{layer + 1}.json"
            if not man.exists():
                continue
            want = json.loads(man.read_text())
            r = H.layer_recipe(MODEL, layer, heads)
            self.assertEqual(H.sha256(H.build_from_recipe(MODEL, r)), want["sha256"], layer)
            checked += 1
        if not checked:
            self.skipTest("no host manifests on file")

    def test_unknown_model_has_no_recipe(self):
        with self.assertRaises(H.Unsupported):
            H.layer_recipe(ROOT / "models" / "not-a-model", 0)


if __name__ == "__main__":
    unittest.main()
