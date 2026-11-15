"""Streamed text never contains half a character."""
from __future__ import annotations

import unittest
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen3-0.6B"


@unittest.skipUnless((MODEL / "tokenizer.json").exists(), "Qwen3-0.6B tokenizer not downloaded")
class StreamTextTests(unittest.TestCase):
    def test_emoji_split_across_tokens_streams_whole(self):
        from transformers import AutoTokenizer

        from mesh.coordinator import StreamText

        tok = AutoTokenizer.from_pretrained(str(MODEL))
        text = "The answer is **a cow**. 🐴 Olé!"
        ids = tok.encode(text, add_special_tokens=False)
        naive = "".join(tok.decode([i]) for i in ids)
        self.assertIn("�", naive)          # the bug: per-token decoding
        stream = StreamText(tok)
        streamed = "".join(stream.push(i) for i in ids)
        self.assertEqual(streamed, text)
        self.assertNotIn("�", streamed)


if __name__ == "__main__":
    unittest.main()
