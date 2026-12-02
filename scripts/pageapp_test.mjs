// The friends app's jobs in the page (11-27): a quick answer, a crew answer, and a Deep Brief
// (plan -> two waves of parts at once -> one brief), against a stand-in crew.
//   node scripts/pageapp_test.mjs
const ROOT = new URL('..', import.meta.url).pathname;
globalThis.window = globalThis;
const store = {};
globalThis.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
globalThis.location = new URL('https://example.test/');
Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'Mozilla/5.0 (Macintosh)', maxTouchPoints: 0 }, configurable: true });
const realFetch = globalThis.fetch;
globalThis.fetch = async (u) => { const p = new URL(String(u), location.href).pathname;
  if (p === '/read') return new Response(JSON.stringify({ url: 'https://example.com/', title: 'Example Domain', text: 'This domain is for use in examples.' }));
  if (p === '/crews') return new Response(JSON.stringify(globalThis.CREWS || { crews: [{ crew: 'net', devices: 2, visitors: 1, mem_mb: 1, need_mb: 1, host: { ready: true, inFlight: 0 } }] }));
  return new Response('{}', { status: 404 }); };
window.__ndcFetch = globalThis.fetch;
const calls = [];
let maxAtOnce = 0, now = 0;
const fakeC = { role: 'device', crew: 'net', meet: { host: 'h' }, fleet: null, facts: { webgpu: true }, contributing: false, start: async () => {}, contribute: () => {},
  async chat(messages, { onText, onRestart } = {}) {
    const q = messages[messages.length - 1].content; calls.push(q);
    now++; maxAtOnce = Math.max(maxAtOnce, now);
    await new Promise((r) => setTimeout(r, 30));
    now--;
    let out;
    if (q.includes('The questions people ask next')) out = ' **Weather**: best months\n2. **Flights**: prices from Charlotte\n3. Hotels - areas to stay\n4. Budget: daily costs\n5. Parks: tickets';
    else if (q.includes("What they'll ask next")) out = ' Car rental: costs\n2. Beaches: which ones';
    else if (q.includes('Write their answer as ONE')) out = '## The answer\nGo in April.\n## The plan\n...';
    else if (q.includes('Your part:')) out = 'Some research.\nKEY FACTS:\n- fact one';
    else if (q === 'restart at the end') { if (onText) onText('Half', 'Half'); if (onRestart) onRestart(); return 'The whole answer.'; }
    else if (q === 'how many cups in a quart?') out = q.includes('research') ? '' : 'Four cups.';
    else out = 'Hello there.';
    if (onText) onText(out, out);
    return out;
  } };
const { startApp, guardPhoneGpu, stallWatchers } = await import(ROOT + 'mesh/static/pageapp.mjs');
const api = await startApp({ code: 't', page: { hasWebGPU: () => false }, makeContributor: () => fakeC });
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
const post = async (path, body) => (await api.handle(new URL(path, location.href), { method: 'POST', body: JSON.stringify(body) })).json();
const get = async (path) => (await api.handle(new URL(path, location.href), {})).json();
const until = async (id) => { for (let i = 0; i < 200; i++) { const j = await get('/jobs/' + id); if (['ready', 'failed', 'cancelled'].includes(j.status)) return j; await new Promise((r) => setTimeout(r, 20)); } return get('/jobs/' + id); };
let j = await post('/jobs', { mode: 'heavy', messages: [{ role: 'user', content: 'hi' }] });
let r = await until(j.id);
check(r.status === 'ready' && r.text === 'Hello there.', 'a crew answer comes back through the page');
calls.length = 0; maxAtOnce = 0;
j = await post('/jobs', { mode: 'heavy', split: true, messages: [{ role: 'user', content: 'Plan a trip to Florida' }] });
r = await until(j.id);
console.log('      crew calls:', calls.length, 'at most at once:', maxAtOnce);
check(r.status === 'ready' && r.text.startsWith('## The answer'), 'Deep Brief finishes with one brief');
check(calls.filter((q) => q.includes('Your part:')).length >= 5, 'it researched the planned parts plus what you might not have thought of');
check(maxAtOnce >= 4, 'parts ran at once (a wave of 4)');
// 11-30 (Butch: wave 2 back, #179): the crew plans wave 2 from what wave 1 found, and wave 2 carries wave 1's facts
check(calls.some((q) => q.includes("What they'll ask next") && q.includes('fact one')), 'wave 2 is planned from what wave 1 found');
// 11-30 (Butch: forecast the next questions): wave 1 = the answer itself + the 2 likeliest next questions + the expert flags
check(calls.some((q) => q.includes('Your part: Answer their request itself')) && calls.some((q) => q.includes('Your part: Answer the question they will ask next: "Weather: best months"')),
  'wave 1 answers the request and the predicted next questions');
check(calls.some((q) => q.includes('Car rental: costs') && q.includes("Already worked out")) && calls.some((q) => q.includes('Budget: daily costs') && q.includes("Already worked out")),
  "wave 2 answers the plan's leftovers and the new topics, carrying wave 1's facts");
check(calls.some((q) => q.includes('Write their answer as ONE') && q.includes('Car rental')), 'the brief merges both waves into one answer');
// 12-01 (Butch: Effort button, Short by default): Short asks for shorter parts and a tighter brief
check(calls.some((q) => q.includes('Your part:') && q.includes('Under 110 words')) && calls.some((q) => q.includes('Write their answer as ONE') && q.includes('under 140 words')),
  'Deep Brief is Short by default (parts under 110 words, the answer under 140)');
{ const before = calls.length;
  const jf = await post('/jobs', { mode: 'heavy', split: true, effort: 'full', messages: [{ role: 'user', content: 'Plan a trip to Florida' }] });
  await until(jf.id); const fc = calls.slice(before);
  check(fc.some((q) => q.includes('Your part:') && q.includes('Under 160 words')) && fc.some((q) => q.includes('Write their answer as ONE') && q.includes('under 200 words')),
    'Effort Full asks for the longer parts and brief'); }
const rv = await post('/jobs/' + j.id + '/revise', { change: 'we are driving' });
r = await until(rv.id);
check(r.status === 'ready' && calls.some((q) => q.includes('Update from the person: we are driving')), 'a change re-runs the brief with the update');
const st = await get('/friends/status?dev=x');
check(st.crew.available === true && st.counts.online === 2, 'status reflects the crews the meeting point reports');
const c2 = await post('/jobs', { mode: 'heavy', messages: [{ role: 'user', content: 'long' }] });
await post('/jobs/' + c2.id + '/cancel', {});
check((await get('/jobs/' + c2.id)).status === 'cancelled', 'a job can be cancelled');
// 11-28 (live: a Deep Brief finished with nothing on screen): the stream was cleared at the end
j = await post('/jobs', { mode: 'heavy', messages: [{ role: 'user', content: 'restart at the end' }] });
r = await until(j.id);
check(r.status === 'ready' && r.text === 'The whole answer.', 'an answer whose stream was cleared at the end still shows in full');
// 11-28 (Butch: "a 4 part answer.. not sure why"): a request one answer covers gets one answer
calls.length = 0;
const planOne = fakeC.chat.bind(fakeC);
fakeC.chat = async (m, o) => (m[m.length - 1].content.includes('The questions people ask next') ? (o.onText && o.onText(' Answer it directly.', ''), ' Answer it directly.') : planOne(m, o));
j = await post('/jobs', { mode: 'heavy', split: true, messages: [{ role: 'user', content: 'how many cups in a quart?' }] });
r = await until(j.id);
fakeC.chat = planOne;
check(r.status === 'ready' && r.text === 'Four cups.' && !calls.some((q) => q.includes('Your part:')), 'a simple request gets one answer, no research parts');
// 11-29 (Butch): one loading bar for the whole crew; a device that finishes doesn't send it back
const crewAt = (gear) => ({ crews: [{ crew: 'net', devices: 2, visitors: 0, mem_mb: 1, need_mb: 1, host: { ready: false, inFlight: 0, phase: 'loading layers' }, gear }] });
const G = 1e9;
const pctNow = async (gear) => { globalThis.CREWS = crewAt(gear); await api.refreshCrews(); const st = await get('/friends/status?dev=x'); return st.crew.loading && st.crew.loading.pct; };
const p1 = await pctNow([{ dev: 'pc', name: 'PC', layers: null, progress: { got: 5 * G, total: 10 * G, rate: 1e7 } }, { dev: 'mac', name: 'Mac', layers: null, progress: { got: 0, total: 5 * G, rate: 0 } }]);
const p2 = await pctNow([{ dev: 'pc', name: 'PC', layers: [0, 29], progress: null }, { dev: 'mac', name: 'Mac', layers: null, progress: { got: 1 * G, total: 5 * G, rate: 1e7 } }]);
check(p1 === 33 && p2 === 73 && p2 >= p1, `the crew's bar combines devices and keeps a finished one counted (${p1}% -> ${p2}%)`);
const p3 = await pctNow([{ dev: 'pc', name: 'PC', layers: [0, 29], progress: null }, { dev: 'mac', name: 'Mac', layers: null, progress: { got: 0.5 * G, total: 5 * G, rate: 1e7 } }]);
check(p3 === p2, `it never goes backwards (${p3}%)`);
globalThis.CREWS = undefined; await api.refreshCrews();
// 11-29 (Butch): a contributing computer starts its asking kit once its crew is ready, not before
{
  let pre = 0; const real = window.NDC_PREFETCH; window.NDC_PREFETCH = () => { pre++; };
  fakeC.contributing = true;
  globalThis.CREWS = { crews: [{ crew: 'net', devices: 2, visitors: 0, mem_mb: 1, need_mb: 1, host: { ready: false, inFlight: 0, phase: 'loading layers' }, gear: [] }] };
  await api.refreshCrews(); const whileLoading = pre;
  globalThis.CREWS.crews[0].host.ready = true; await api.refreshCrews();
  check(whileLoading === 0 && pre >= 1, `the kit starts when the crew is ready, not during the layer download (${whileLoading} -> ${pre})`);
  fakeC.contributing = false; window.NDC_PREFETCH = real; globalThis.CREWS = undefined; await api.refreshCrews();
}
// 11-29 (Butch): a link in the question is read and its text goes along with the question
calls.length = 0;
j = await post('/jobs', { mode: 'heavy', messages: [{ role: 'user', content: 'Summarize https://example.com please' }] });
r = await until(j.id);
check(r.status === 'ready' && calls.some((q) => q.includes('[Page: Example Domain (https://example.com)]') && q.includes('This domain is for use in examples.') && q.includes('My message:\nSummarize https://example.com please')),
  'a linked page is read and its text goes to the crew with the question');
// 11-29 (Butch: jobs survive leaving the page): a Deep Brief and a crew answer saved half-way are
// picked up when the app opens again: finished parts aren't redone, written words are kept
{
  store.ndc_jobs = JSON.stringify([
    { id: 'pdeep1', mode: 'heavy', status: 'processing', text: '', t0: Date.now(), body: { mode: 'heavy', split: true, messages: [{ role: 'user', content: 'Plan a trip to Florida' }] },
      ckpt: { topics: [['Weather', 'Weather: best months'], ['Flights', 'Flights: prices'], ['Hotels', 'Hotels - areas']], parts: [{ title: 'Weather', text: 'Some research.\nKEY FACTS:\n- April' }, { title: 'Flights', text: 'Some research.\nKEY FACTS:\n- cheap' }], brief: '' } },
    { id: 'pplain1', mode: 'heavy', status: 'processing', text: 'The capital', t0: Date.now(), body: { mode: 'heavy', messages: [{ role: 'user', content: 'restart at the end' }] } },
  ]);
  calls.length = 0;
  const api2 = await startApp({ code: 't2', page: { hasWebGPU: () => false }, makeContributor: () => fakeC });
  const until2 = async (id) => { for (let i = 0; i < 300; i++) { const j = await (await api2.handle(new URL('/jobs/' + id, location.href), {})).json(); if (['ready', 'failed'].includes(j.status)) return j; await new Promise((r) => setTimeout(r, 20)); } return {}; };
  const d1 = await until2('pdeep1'), p1 = await until2('pplain1');
  const redone = calls.filter((q) => q.includes('Your part: Weather') || q.includes('Your part: Flights') || q.includes('The questions people ask next')).length;
  check(d1.status === 'ready' && d1.text.startsWith('## The answer') && redone === 0 && calls.some((q) => q.includes('Your part: Hotels')),
    `a Deep Brief picks up after a reload: finished parts kept, only the rest asked (${redone} redone)`);
  check(p1.status === 'ready' && p1.text.startsWith('The capital') && calls.some((q) => q.includes('restart at the end\n<<reply starts>>The capital')),
    `a crew answer picks up from its saved words (${JSON.stringify(p1.text)})`);
}
// 11-29 (Butch, iPhone): a question asked while the crew is getting ready waits for it instead of failing
{
  globalThis.CREWS = { crews: [{ crew: 'net', devices: 2, visitors: 0, mem_mb: 1, need_mb: 1, host: { ready: false, inFlight: 0, phase: 'loading layers' }, gear: [] }] };
  await api.refreshCrews();
  const w = await post('/jobs', { mode: 'heavy', messages: [{ role: 'user', content: 'hi' }] });
  await new Promise((r) => setTimeout(r, 400));
  const mid = await get('/jobs/' + w.id);
  globalThis.CREWS.crews[0].host.ready = true; await api.refreshCrews();
  let fin = {}; for (let i = 0; i < 80; i++) { fin = await get('/jobs/' + w.id); if (['ready', 'failed'].includes(fin.status)) break; await new Promise((r) => setTimeout(r, 100)); }
  check(/Waiting for the crew/.test(mid.progress || '') && fin.status === 'ready' && fin.text === 'Hello there.', `a question waits for the crew to be ready, then goes (${mid.progress ? 'waited' : 'did not wait'}, ${fin.status})`);
  globalThis.CREWS = undefined; await api.refreshCrews();
}
// Contribute: the device's status messages reach the app (11-27: a self-calling wrapper overflowed)
const heard = [];
window.NDC_PAGEHOST.startWorkerPage({ say: (t) => heard.push(t) });
let ok = true;
try { fakeC.say('speed: 3.9 ms per layer'); } catch (e) { ok = false; console.log('      ' + e.message); }
check(ok && heard.includes('speed: 3.9 ms per layer') && heard.includes('connected to coordinator'), 'Contribute: device messages reach the app (no loop)');
// 12-01 (Butch: phones get the graphics pass back, with a safety net): a stall while it runs
// switches this phone to its processor for good; a stall with no pass running doesn't
{
  let calls = 0;
  const g = guardPhoneGpu(async () => { calls++; await new Promise((r) => setTimeout(r, 20)); return new Float32Array(4); });
  const a = await g(new Float32Array(4));
  const t0 = performance.now() + 60000;                      // a stall long after the pass: ignored
  for (const f of stallWatchers) f(1500, t0, t0 + 2500);
  const b = await g(new Float32Array(4));
  const p = g(new Float32Array(4)); const now = performance.now();
  for (const f of stallWatchers) f(1800, now - 10, now + 1790);   // a stall while it runs
  await p;
  const c = await g(new Float32Array(4));
  check(a && b && c === null && calls === 3 && String(localStorage.getItem('ndc_gpu_phone')).startsWith('no:the page stalled 1.8 s'),
    `the phone graphics pass switches off for good when the page stalls while it runs (${calls} passes, then ${c === null ? 'processor' : 'still on'})`);
}
console.log(fails ? `${fails} FAILED` : 'PAGE APP JOBS: ALL PASS');
process.exit(fails ? 1 : 0);
