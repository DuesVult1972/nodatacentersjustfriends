"""The browser tokenizer (mesh/static/scout_tok.js) against Hugging Face's, run in Node."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import os as _os
import unittest as _ut
NEEDS_06B = _ut.skipUnless(_os.path.exists(_os.path.join(_os.path.dirname(__file__), '..', 'models', 'Qwen3-0.6B', 'config.json')), 'needs models/Qwen3-0.6B (deleted to free disk; the page tests use fixtures/)')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = [
    "hi there", "Hello, world!", "  leading and trailing  ", "Plan a picnic in three short steps",
    "It's what I'd've done; they're here.", "I'M SHOUTING, YOU'LL SEE", "numbers 1234567 and 3.14159 and 1,000",
    "tabs\tand\nnewlines\r\n\r\nend", "emoji 🦊🏕️✨ and 中文汉字 and العربية and русский",
    "café naïve résumé (NFC vs NFD: café)", "code: def f(x):\n    return x**2  # square",
    "<|im_start|>user\nhi<|im_end|>\n", "<think>\n\n</think>\n\n", "a" * 300, "!!!???...---",
    "https://example.com/path?q=1&b=2#frag", "  \n  \n", "Ünïcödé ŝtüff and ßharp", "日本語のテキストです。",
]
CHATS = [
    [{"role": "user", "content": "hi there"}],
    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
     {"role": "user", "content": "Plan a picnic"}],
    [{"role": "user", "content": "  spaced  "}, {"role": "assistant", "content": "<think>\nhm\n</think>\n\nSure."},
     {"role": "user", "content": "more"}],
]


@unittest.skipUnless(shutil.which("node"), "needs node")
@NEEDS_06B
class ScoutTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        from mesh.scout_local import tokenizer_payload
        cls.hf = AutoTokenizer.from_pretrained(str(ROOT / "models" / "Qwen3-0.6B"))
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / "tok.json").write_text(json.dumps(tokenizer_payload(ROOT / "models" / "Qwen3-0.6B")))
        (cls.tmp / "cases.json").write_text(json.dumps({"texts": CASES, "chats": CHATS}))
        (cls.tmp / "run.mjs").write_text(f"""
import {{ makeTokenizer, chatPrompt }} from {json.dumps(str(ROOT / 'mesh/static/scout_tok.js'))};
import fs from 'fs';

const tok = makeTokenizer(JSON.parse(fs.readFileSync({json.dumps(str(cls.tmp / 'tok.json'))}, 'utf8')));
const c = JSON.parse(fs.readFileSync({json.dumps(str(cls.tmp / 'cases.json'))}, 'utf8'));
const out = {{ texts: c.texts.map((t) => tok.encode(t)), chats: c.chats.map((m) => chatPrompt(m)),
  decoded: c.texts.map((t) => tok.decode(tok.encode(t), {{ skipSpecial: false }})),
  streamed: c.texts.map((t) => {{ const d = tok.decoder({{ skipSpecial: false }}); return tok.encode(t).map(d).join(''); }}) }};
console.log(JSON.stringify(out));
""")
        res = subprocess.run(["node", str(cls.tmp / "run.mjs")], capture_output=True, text=True, timeout=120)
        if res.returncode:
            raise RuntimeError(res.stderr)
        cls.js = json.loads(res.stdout)

    def test_token_ids_match(self):
        for text, ids in zip(CASES, self.js["texts"]):
            self.assertEqual(ids, self.hf.encode(text, add_special_tokens=False), repr(text))

    def test_decode_round_trip(self):
        for text, back, streamed in zip(CASES, self.js["decoded"], self.js["streamed"]):
            want = self.hf.decode(self.hf.encode(text, add_special_tokens=False))
            self.assertEqual(back, want, repr(text))
            self.assertEqual(streamed, want, repr(text))        # token-by-token, as Scout streams

    def test_chat_template_matches(self):
        for msgs, got in zip(CHATS, self.js["chats"]):
            want = self.hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
            self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
