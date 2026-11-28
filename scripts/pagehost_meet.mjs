// Step 2 milestone 3 (Decision #184): the whole path the way real devices will use it.
// Cloudflare's local runner serves the meeting point; three simulated browsers join it;
// the capable one wins the host lease; the other two find it through the meeting point
// and open real WebRTC links to it (node-datachannel); the page host loads the model's
// halves onto them with the frames devices already speak and answers the test prompts.
// The answers must be the Python host's, word for word.
//
//   node scripts/pagehost_meet.mjs http://127.0.0.1:8795 Qwen3-0.6B 28 /tmp/qm-sim/reference.json
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync, unlinkSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createRequire } from 'node:module';

const [ORIGIN, MODEL, LAYERS, REF] = process.argv.slice(2);
const ref = JSON.parse(readFileSync(REF, 'utf8')).answers;
const ROOT = new URL('..', import.meta.url).pathname;
const require = createRequire(ROOT + 'scripts/package.json');
const { RTCPeerConnection } = await import(require.resolve('node-datachannel/polyfill'));
globalThis.RTCPeerConnection = RTCPeerConnection;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// browser things the page code expects (the origin serves layers, edges, tokenizer)
globalThis.window = globalThis;
globalThis.location = new URL(ORIGIN + '/worker');
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(new URL(String(u), ORIGIN), o);
const store = {};
globalThis.localStorage = { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
try { Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'node-sim', maxTouchPoints: 0 }, configurable: true }); } catch (e) {}

// 1. the meeting point (local Cloudflare runner)
const PORT = 8900 + Math.floor(Math.random() * 300);
const meet = spawn('npx', ['wrangler', 'dev', '--local', '--var', 'CREWS_CACHE_S:0', '--port', String(PORT), '--persist-to', `/tmp/ndcjf-meet-ph-${PORT}`,
  '--var', 'GATHER_MS:500', '--var', 'TICK_MS:250'], { cwd: ROOT + 'meet', stdio: ['ignore', 'pipe', 'pipe'] });
let mlog = ''; meet.stdout.on('data', (d) => { mlog += d; }); meet.stderr.on('data', (d) => { mlog += d; });
for (let i = 0; ; i++) {
  try { if ((await realFetch(`http://127.0.0.1:${PORT}/healthz`)).ok) break; } catch (e) {}
  if (i > 120) { console.log(mlog.slice(-1500)); throw new Error('meeting point did not start'); }
  await sleep(500);
}
const MEET = `ws://127.0.0.1:${PORT}/meet?token=nodatacentersjustfriends`;

let exitCode = 1;
try {
  const dir = mkdtempSync(tmpdir() + '/phm-');
  writeFileSync(`${dir}/shader.mjs`, await (await realFetch(ORIGIN + '/shader.js')).text());
  const page = await import(`${dir}/shader.mjs`);
  unlinkSync(`${dir}/shader.mjs`);
  const { loadEdges, PageCoordinator, RemoteStage } = await import(ROOT + 'mesh/static/pagehost.mjs');
  const { MeetClient } = await import(ROOT + 'mesh/static/meetclient.mjs');
  const tokMod = await import(ROOT + 'mesh/static/scout_tok.js');
  const tok = tokMod.makeTokenizer(await (await realFetch(ORIGIN + '/host/tokenizer.json')).json());

  // 2. the capable browser: a host candidate
  const links = [];
  const hostPage = new MeetClient({ url: MEET, dev: 'laptop-host', name: 'laptop', score: 50, ice: [],
                                    onLink: (link, from) => links.push({ link, from }) });
  // 3. two devices that can't host: they follow the host and link to it
  const devices = ['phone-a', 'phone-b'].map((dev) => {
    const m = new MeetClient({ url: MEET, dev, name: dev, score: 0, ice: [] });
    m.onHost = async ({ dev: h, me }) => {
      if (!h || me) return;
      try {
        const link = await m.linkToHost();
        page.workerMain({ shardUrl: '/shard', wsUrl: '', connect: () => link, onStatus: () => {} });
      } catch (e) { console.log(`${dev}: ${e.message}`); }
    };
    return m;
  });
  const t0 = Date.now();
  for (let i = 0; i < 80 && links.length < 2; i++) await sleep(250);
  if (links.length < 2) throw new Error(`only ${links.length} device links reached the host (host: ${hostPage.host})`);
  console.log(`host elected: ${hostPage.host}; ${links.length} WebRTC links in ${((Date.now() - t0) / 1000).toFixed(1)} s (${links.map((l) => l.from).join(', ')})`);

  // 4. the page host loads the halves onto the devices and answers
  const edges = await loadEdges('', fetch);
  const half = Math.floor(+LAYERS / 2);
  const stages = [];
  for (const [i, { link, from }] of links.entries()) {
    const st = new RemoteStage(link, from);
    await st.load(MODEL, i === 0 ? 0 : half, i === 0 ? half : +LAYERS);
    stages.push(st);
  }
  console.log(`layers loaded: ${stages.map((s) => `${s.name} ${s.layers.join('-')}`).join(', ')}`);
  const co = new PageCoordinator(edges, stages);
  let fail = 0;
  for (const [prompt, want] of Object.entries(ref)) {
    const ids = tok.encode(tokMod.chatPrompt([{ role: 'user', content: prompt }]));
    const t = Date.now();
    const { ids: out } = await co.generateIds(ids, 24);
    const dec = tok.decoder();
    const text = out.map((i) => dec(i)).join('').trim();
    if (text !== want) fail++;
    console.log(`${text === want ? 'SAME' : 'DIFF'} ${((Date.now() - t) / 1000).toFixed(1)} s  ${JSON.stringify(text)}`);
  }
  console.log(fail ? `${fail} DIFFERENT` : 'ALL SAME AS THE PYTHON HOST (through the meeting point, over WebRTC)');
  exitCode = fail ? 1 : 0;
  hostPage.close(); devices.forEach((d) => d.close());
  for (const { link } of links) link.close();
} catch (e) {
  console.log('FAIL: ' + e.message);
} finally {
  meet.kill('SIGTERM');
  setTimeout(() => process.exit(exitCode), 500);
}
