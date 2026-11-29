// Each model gets its own prompt format (11-29: the crew answered nothing for two days because
// it got Scout's empty thinking block; offline the same 30B said <|im_start|> with it, "Paris"
// without). scripts/offline_crew.mjs is the full-model proof (slow, downloads ~17 GB).
const ROOT = new URL('..', import.meta.url).pathname;
const { promptFor, chatPrompt } = await import(ROOT + 'mesh/static/scout_tok.js');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const m = [{ role: 'user', content: 'What is the capital of France?' }];
const crew = promptFor({ model_id: 'Qwen3-30B-A3B-2507-AWQ.q4' })(m);
check(!crew.includes('<think>') && crew.endsWith('<|im_start|>assistant\n'), 'the 30B crew (2507 Instruct) gets its own format, no thinking block');
check(promptFor({ model_id: 'Qwen3-1.7B.q4' })(m).includes('<think>\n\n</think>'), 'Scout (hybrid 1.7B) keeps the empty thinking block');
check(promptFor({ model_id: 'x', no_think: true })(m).endsWith('<|im_start|>assistant\n'), 'a model file can say no thinking block');
const pre = promptFor({ model_id: 'Qwen3-30B-A3B-2507-AWQ.q4' })([{ role: 'user', content: 'Plan it\n<<reply starts>>Here is the plan:\n1.' }]);
check(pre.endsWith('<|im_start|>assistant\nHere is the plan:\n1.'), 'a reply that starts pre-written still works');
check(chatPrompt(m).includes('<think>'), 'the plain format is unchanged for everything else');
console.log(fails ? `${fails} FAILED` : 'PROMPT FORMATS: ALL PASS');
process.exit(fails ? 1 : 0);
