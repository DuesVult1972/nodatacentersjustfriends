# Hiding conversations from the devices that compute them

Research notes, 2026-11-27. Short version: **no known method hides a conversation from
untrusted devices at internet speed when the model's weights are public.** Every serious
project, including Petals, the closest one to ours, says the same thing. The practical answer is
to choose **who** computes a conversation, and to tell people plainly what a public crew can
see.

## What leaks today

| Who | Sees | How bad |
|---|---|---|
| The crew's **host** (any capable browser can win the lease) | the question and the answer as plain text | **Worst.** A stranger who hosts reads everything. |
| **Devices** carrying layers | the hidden numbers between layers, for every word | Readable by a skilled attacker. Qu et al. (IEEE S&P 2025) rebuilt prompts from intermediate activations with high token accuracy. |
| **Helpers** checking math | a few rows of those numbers | Small, same kind |
| Meeting point, directory | who is connected, how much memory, words counted | No content |
| Peers over WebRTC | your internet address | Already said on the page |

## What the research offers, and why none of it fits yet

- **Scrambling the hidden numbers** (permutations, STIP, PermLLM). With public weights the
  scrambling can be undone: an ICML 2025 attack reports ≥97% exact recovery against
  permutation schemes (disputed in review, but a 2026 survey lists them as broken in this
  setting).
- **Fresh mixing per batch** (GELO, 2026). Strong in tests and exact in float32, but the
  mixing and the attention math have to happen on a trusted machine every layer, with a round
  trip each time. Fine inside a data center (the paper measures +20% to +450%). Over home
  internet it means several trips per layer per word: a 48-layer model would take seconds
  per word.
- **Splitting tokens across nodes** (Cascade, 2025). No trusted hardware needed, about 8×
  slower than plain, but it needs several synchronous rounds per layer and was measured at
  0.38 ms latency (a LAN). At 50 ms between homes it's unusable. Its own analysis says the
  first layer's numbers map straight back to words.
- **Cryptography** (secret sharing / MPC, homomorphic encryption). Provably private,
  20–1000× slower even on LANs.
- **Training a privacy layer** (information-theoretic defenses, 2026). Cuts attack success
  by about 35%. That helps, but it isn't protection, and it changes the model's answers.
- **Secure enclaves** (TEEs). Not available to web pages.

## Built (11-27)
- **Computers keep their words:** the asker's own device runs the first and last layer and talks
  straight to the chain's first and last device; the host never sees text or the numbers
  (`DIRECT=1 words_local_test`: host handled 0 steps, no extra trip).
- **Phones keep their words (opt-in):** a 4-bit copy of the output layer (~155 MB for the 30B)
  finds the likely words; the exact rows of the 20,000 most common words pick the winner with
  the same arithmetic as the full layer. A rare finalist that could win is fetched from Hugging
  Face with 15 decoys. Built by streaming Hugging Face's copy once (~700 MB), ~330 MB kept.
  Tested: same word as the full layer 43 of 43 (`PHONE=1 DIRECT=1 words_local_test`), 2 rare
  fetches. **Honest limits:** the winner being among the 4-bit copy's 32 finalists is measured
  (2,265 of 2,265), not proven; the output step costs ~0.2 s a word on this Mac in plain JS, so
  older iPhones need measuring (and probably WebAssembly); Hugging Face sees a few word ids hidden
  among decoys.
- **Friends-only crews**, the postcard wording, a VPN line for addresses.

## What we can do now (recommended, in order)

1. **Friends-only crews (private mode).** You make a crew code and give it to people you
   trust. That crew's devices only take work for people with the code, and your questions
   only go to that crew. No strangers compute your conversation. This is the name of the
   project: no data centers, just *friends*. Petals recommends the same ("a private swarm
   hosted by people you trust").
2. **Trusted hosts only.** Today any strong browser can win the host lease after 3 minutes,
   and the host reads plain text. Until there's a reason to trust strangers, only devices
   marked trusted (the owner's machines, or a friends-only crew's own devices) may host.
   Cost: the network pauses when no trusted host is online.
3. **Plain words on the page, stronger:** a public crew is like a postcard. Strangers'
   devices could read it if they tried. Don't ask a public crew anything private; use a
   friends-only crew for that.
4. **Defense in depth for public crews** (makes snooping harder, not impossible): the host
   keeps the first and last layers (devices never see the first layer's numbers, the easiest
   to read back), conversations from different people share batches, and devices never
   learn who asked.
5. **Keep watching.** Mixing schemes like GELO get practical if a crew's devices are in one
   home (LAN latency) or if browsers ever get enclaves. Then a friends-only crew in one
   house could also hide from its own members.

## Sources
- Qu et al., *Prompt Inversion Attack against Collaborative Inference of Large Language Models*, IEEE S&P 2025: https://arxiv.org/abs/2503.09022
- Petals (Borzunov et al.), *Distributed Inference and Fine-tuning of Large Language Models Over The Internet*: https://arxiv.org/abs/2312.08361
- *An Attack to Break Permutation-Based Private Third-Party Inference Schemes for LLMs*, ICML 2025: https://pith.science/paper/2505.18332
- *SoK: Confidential Transformer Inference and Retrieval-Augmented Generation*, 2026: https://eprint.iacr.org/2026/1544.pdf
- GELO, *Good-Enough LLM Obfuscation*, 2026: https://arxiv.org/abs/2603.05035
- Cascade, *Token-Sharded Private LLM Inference*, 2025: https://arxiv.org/abs/2507.05228
- *Defense Against Prompt Inversion Attacks: An Information-Theoretic Approach*, 2026: https://arxiv.org/abs/2606.11592
- STIP, *Secure Transformer Inference Protocol*: https://arxiv.org/abs/2312.00025
