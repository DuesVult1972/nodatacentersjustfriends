// Qwen3 tokenizer + chat template for Scout running on a device (2026-11-21).
// Byte-level BPE exactly like Hugging Face's tokenizer.json for Qwen2/Qwen3:
// NFC, the Qwen pre-tokenizer regex, GPT-2 byte<->unicode map, ranked merges,
// added/special tokens matched before anything else. Checked against the real
// tokenizer by tests/test_scout_tok.py (runs this file in Node).
//
// data = { vocab: [token string by id], merges: ["a b", ...], added: {content: id} }

// Qwen's split pattern, with (?i:'s|'t|...) written out (JS has no inline (?i:)).
const PRE = new RegExp(
  "'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]" +
  "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+", 'gu');

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCodePoint(cs[i]); dec.set(String.fromCodePoint(cs[i]), b); });
  return { enc, dec };
}

export function makeTokenizer(data) {
  const { enc: B2U, dec: U2B } = bytesToUnicode();
  const toId = new Map();
  data.vocab.forEach((t, i) => { if (t !== null && t !== undefined) toId.set(t, i); });
  const added = Object.entries(data.added || {}).sort((a, b) => b[0].length - a[0].length);
  for (const [t, id] of added) toId.set(t, id);
  const idToTok = data.vocab.slice();
  for (const [t, id] of added) idToTok[id] = t;
  const addedRe = added.length ? new RegExp(added.map(([t]) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'g') : null;
  const addedIds = new Set(added.map(([, id]) => id));
  const rank = new Map();
  data.merges.forEach((m, i) => rank.set(m, i));
  const cache = new Map();
  const utf8 = new TextEncoder();

  function bpe(word) {                       // word: byte-level unicode string
    const hit = cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = rank.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], out = [];
      for (let i = 0; i < parts.length; i++) {      // merge every occurrence of this pair
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i++; }
        else out.push(parts[i]);
      }
      parts = out;
    }
    const ids = parts.map((p) => { const id = toId.get(p); if (id === undefined) throw new Error('no token for ' + JSON.stringify(p)); return id; });
    if (cache.size < 50000) cache.set(word, ids);
    return ids;
  }
  function encodeOrdinary(text, out) {
    for (const m of text.normalize('NFC').matchAll(PRE)) {
      const bytes = utf8.encode(m[0]);
      let w = '';
      for (const b of bytes) w += B2U[b];
      for (const id of bpe(w)) out.push(id);
    }
  }
  function encode(text) {
    const out = [];
    if (!addedRe) { encodeOrdinary(text, out); return out; }
    let last = 0;
    for (const m of text.matchAll(addedRe)) {
      if (m.index > last) encodeOrdinary(text.slice(last, m.index), out);
      out.push(toId.get(m[0]));
      last = m.index + m[0].length;
    }
    if (last < text.length) encodeOrdinary(text.slice(last), out);
    return out;
  }
  // Streaming decode: bytes held back until they form whole UTF-8 characters.
  function decoder({ skipSpecial = true } = {}) {
    const td = new TextDecoder('utf-8', { fatal: false });
    return (id) => {
      const t = idToTok[id];
      if (t === undefined) return '';
      if (addedIds.has(id)) return skipSpecial ? '' : t;
      const bytes = new Uint8Array(Array.from(t).map((c) => U2B.get(c)));
      return td.decode(bytes, { stream: true });
    };
  }
  function decode(ids, opts) { const d = decoder(opts); return ids.map(d).join(''); }
  return { encode, decode, decoder, id: (t) => toId.get(t), vocabSize: idToTok.length };
}

// Qwen3 chat template with thinking off (what the host uses for Scout:
// apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)).
// the text after REPLY_PREFIX in the last message starts the assistant's turn (the Python
// host's rule, mesh/friends.py: completion beats instructions for the planning prompts)
export const REPLY_PREFIX = '\n<<reply starts>>';
// 11-29 (found offline: the crew answered nothing since the host moved into the browser): the
// empty thinking block is the hybrid Qwen3 models' format (Scout 1.7B). Qwen3 "2507" Instruct
// models never saw it and read it as "my turn is over" (first word <|im_start|>); they get their
// own format. Offline, same model and files: with the block -> <|im_start|>; without -> "Paris".
export function promptFor(model) {
  const think = !(model && (model.no_think || /-2507/.test(String(model.model_id || model.shard_model || ''))));
  return (messages) => chatPrompt(messages, { think });
}
export function chatPrompt(messages, { think = true } = {}) {
  let s = '', prefix = '';
  const last = messages.length ? messages[messages.length - 1] : null;
  if (last && String(last.content).includes(REPLY_PREFIX)) {
    const [body, pre] = String(last.content).split(REPLY_PREFIX);
    prefix = pre; messages = messages.slice(0, -1).concat([{ ...last, content: body.replace(/\s+$/, '') }]);
  }
  for (const m of messages) {
    if (m.role !== 'user' && m.role !== 'assistant' && m.role !== 'system') continue;
    let c = String(m.content);
    if (m.role === 'assistant') c = c.split('</think>').pop().replace(/^\n+/, '');   // the template drops old thinking
    s += `<|im_start|>${m.role}\n${c}<|im_end|>\n`;
  }
  return s + (think ? '<|im_start|>assistant\n<think>\n\n</think>\n\n' : '<|im_start|>assistant\n') + prefix;
}
