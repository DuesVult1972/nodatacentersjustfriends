// A private answer that fails mid-way carries on from the words already written (11-29): the
// retry sends them as the start of the reply, the text on screen isn't wiped, and a reply that
// already started pre-written keeps that start.
const ROOT = new URL('..', import.meta.url).pathname;
globalThis.window = globalThis; globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
const { Contributor } = await import(ROOT + 'mesh/static/contribute.mjs');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const run = async (question) => {
  const sent = []; let calls = 0, wiped = false, shown = '';
  const fake = { fleet: null, meet: { host: 'h' }, chatLink: Promise.resolve({}), askKit: () => {}, _dropChat() {}, log() {},
    async _askPrivate(link, messages, maxTokens, { onText }) {
      sent.push(messages[messages.length - 1].content); calls++;
      if (calls === 1) { onText('The capital', 'The capital'); onText(' of France', 'The capital of France'); throw new Error('a device left'); }
      onText(' is Paris.', ' is Paris.'); return ' is Paris.';
    } };
  const out = await Contributor.prototype.chat.call(fake, [{ role: 'user', content: question }], { maxTokens: 50, tries: 3,
    onText: (w, all) => { shown = all; }, onRestart: () => { wiped = true; } });
  return { out, sent, wiped, shown };
};
const a = await run('What is the capital of France?');
check(a.out === 'The capital of France is Paris.' && a.shown === a.out, `the answer carries on and reads whole (${JSON.stringify(a.out)})`);
check(!a.wiped, 'the words already on screen are not wiped');
check(a.sent[1].endsWith('\n<<reply starts>>The capital of France'), 'the retry hands the crew the words written so far as the start of its reply');
const b = await run('Plan it\n<<reply starts>>Here is the plan:\n1.');
check(b.sent[1].endsWith('<<reply starts>>Here is the plan:\n1.The capital of France'), 'a reply that started pre-written keeps that start');
// 11-29 (Butch: fast contributors get faster crews): line order at a host
const fl = { fleet: { devices: new Map([['rtx', { measured: { kind: 'desktop', ms_per_layer: 3.4 } }], ['oldlaptop', { measured: { kind: 'desktop', ms_per_layer: 9 } }], ['phone', { measured: { kind: 'ios', ms_per_layer: 5 } }]]) } };
const pr = (who) => Contributor.prototype._priority.call(fl, who);
check(pr('rtx') === 2 && pr('oldlaptop') === 1 && pr('phone') === 1 && pr('stranger') === 0, `a fast contributor goes first, then other helpers, then askers (${pr('rtx')}, ${pr('oldlaptop')}, ${pr('phone')}, ${pr('stranger')})`);
console.log(fails ? `${fails} FAILED` : 'ANSWERS CARRY ON: ALL PASS');
process.exit(fails ? 1 : 0);
