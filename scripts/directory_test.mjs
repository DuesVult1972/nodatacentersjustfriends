// The directory on its own (no Cloudflare runner): speed pools (11-27, Butch: "slow devices get
// pooled with slow devices, fast with fast").
//   node scripts/directory_test.mjs
const ROOT = new URL('..', import.meta.url).pathname;
const { Directory } = await import(ROOT + 'meet/src/directory.js');
let fails = 0;
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails++; };
function makeDir(store = new Map()) {
  const ctx = { storage: { get: async (k) => Array.isArray(k) ? new Map(k.filter((x) => store.has(x)).map((x) => [x, store.get(x)])) : store.get(k), put: async (k, v) => { if (typeof k === 'object') for (const [a, b] of Object.entries(k)) store.set(a, b); else store.set(k, v); },
                            list: async ({ prefix = '' } = {}) => new Map([...store].filter(([k]) => k.startsWith(prefix))), delete: async (k) => store.delete(k) },
                blockConcurrencyWhile: (fn) => fn() };
  const dd = new Directory(ctx, { NEED_MB: '1000' }); dd._store = store; return dd;
}
const get = async (d, q) => (await d.fetch(new Request('https://dir/crew?' + new URLSearchParams(q)))).json();
const report = async (d, crew, devices, ready) => (await d.fetch(new Request('https://dir/report', { method: 'POST',
  body: JSON.stringify({ crew, model: 'default', devices, host: ready ? { dev: devices[0].dev, ready: true, inFlight: 0 } : null }) }))).json();

// 1. nothing runs yet: a fast and a slow device pool together (Butch's two machines, no friends)
let d = makeDir();
const a = await get(d, { dev: 'fastpc1', role: 'device', mem: 700, tier: 'fast' });
const b = await get(d, { dev: 'slowmac', role: 'device', mem: 700, tier: 'slow' });
console.log('     ', a.crew, a.why, '|', b.crew, b.why);
check(a.crew === b.crew, 'with nothing running, fast and slow pool together (no one waits)');

// 2. the network runs: fast devices start a fast crew instead of joining a slow one
d = makeDir();
await report(d, 'net', [{ dev: 'r1', role: 'device', mem: 700, tier: 'fast' }, { dev: 'r2', role: 'device', mem: 700, tier: 'fast' }], true);
const s1 = await get(d, { dev: 'slowone', role: 'device', mem: 600, tier: 'slow' });
const f1 = await get(d, { dev: 'fastone', role: 'device', mem: 600, tier: 'fast' });
const s2 = await get(d, { dev: 'slowtwo', role: 'device', mem: 600, tier: 'slow' });
const f2 = await get(d, { dev: 'fasttwo', role: 'device', mem: 600, tier: 'fast' });
console.log('     ', [s1, f1, s2, f2].map((x) => `${x.crew} (${x.why})`).join('; '));
check(s1.crew !== 'net' && s1.crew === s2.crew, 'slow devices form a slow crew');
check(f1.crew === f2.crew && f1.crew !== s1.crew, 'fast devices form their own crew');
const list = (await (await d.fetch(new Request('https://dir/crews'))).json()).crews;
check(list.find((c) => c.crew === 'net').tier === 'fast', 'the network view knows each crew\'s speed');

// 3. no tier (older pages) behaves as before
d = makeDir();
const o1 = await get(d, { dev: 'oldpage1', role: 'device', mem: 700 });
const o2 = await get(d, { dev: 'oldpage2', role: 'device', mem: 700 });
check(o1.crew === o2.crew, 'pages without a speed fill the forming crew as before');
// 4. a phone that carries no layers joins the running crew, never a crew of its own
d = makeDir();
await report(d, 'net', [{ dev: 'r1', role: 'device', mem: 1400, tier: 'fast' }], true);
const ph = await get(d, { dev: 'phoneone', role: 'device', mem: 0, tier: 'slow' });
check(ph.crew === 'net', `a phone (no layers) helps the running crew (${ph.crew}: ${ph.why})`);
// 5. (11-28 live) an iPhone left listed alone in an old empty crew joins the crew everyone is in
d = makeDir();
await report(d, 'net', [{ dev: 'macbook1', role: 'device', mem: 700 }, { dev: 'pcdesk1', role: 'device', mem: 700 }], false);
await report(d, 'net-3', [{ dev: 'iphone01', role: 'device', mem: 400 }], false);
const ip = await get(d, { dev: 'iphone01', role: 'device', mem: 400, prev: 'net-3' });
check(ip.crew === 'net', `a device alone in an empty crew pools with everyone (${ip.crew}: ${ip.why})`);
// and a device that is really part of its crew stays
const mc = await get(d, { dev: 'macbook1', role: 'device', mem: 700, prev: 'net' });
check(mc.crew === 'net' && /already/.test(mc.why), 'a device in a real crew stays there');
// 9. (11-29, Butch) friends, nicknames, leaderboard
d = makeDir();
await get(d, { dev: 'friendaa', role: 'device', mem: 700, ref: 'inviter1' });
await get(d, { dev: 'friendaa', role: 'device', mem: 700, ref: 'inviter1' });           // counted once
await get(d, { dev: 'friendbb', role: 'device', mem: 700, ref: 'inviter1' });
await get(d, { dev: 'selfself', role: 'device', mem: 700, ref: 'selfself' });           // never yourself
d._store.set('w:inviter1', { words: 500, layer_words: 9000 }); d._store.set('w:friendaa', { words: 1200, layer_words: 20000 }); d._store.set('w:lurker01', { words: 0 });
await d.fetch(new Request('https://dir/profile', { method: 'POST', body: JSON.stringify({ dev: 'friendaa', nick: '  Butch <b>Fox</b>!!  ' }) }));
const st1 = await (await d.fetch(new Request('https://dir/stats?dev=inviter1'))).json();
const lb = await (await d.fetch(new Request('https://dir/leaderboard?dev=inviter1'))).json();
check(st1.friends === 2, `a friend's first contribution with your link counts once (${st1.friends} friends; repeats and yourself don't count)`);
check(lb.top.length === 2 && lb.top[0].nick === 'Butch Fox' && lb.top[1].you && lb.top[1].friends === 2 && /Fox \d{4}$/.test(lb.top[1].nick) && lb.your_rank === 2,
  `the leaderboard ranks by words helped, nicknames only (fox names by default), and shows your place (${JSON.stringify(lb.top.map((r) => [r.rank, r.nick, r.words, r.friends]))})`);
// 8. (11-29 live) a phone offering a little memory joins the answering crew, never a crew of its own
d = makeDir();
await report(d, 'net', [{ dev: 'fastpc01', role: 'device', mem: 900, tier: 'fast' }, { dev: 'fastpc02', role: 'device', mem: 900, tier: 'fast' }], true);
const iph = await get(d, { dev: 'iphone77', role: 'device', mem: 64, tier: 'slow' });
check(iph.crew === 'net', `a phone with little memory helps the running crew (${iph.crew}: ${iph.why})`);
// 7. (11-29, Butch: fast contributors get faster crews) someone only asking goes to the slower ready crew
d = makeDir();
await report(d, 'net', [{ dev: 'fastpc01', role: 'device', mem: 700, tier: 'fast' }, { dev: 'fastpc02', role: 'device', mem: 700, tier: 'fast' }], true);
await report(d, 'net-2', [{ dev: 'oldmac01', role: 'device', mem: 700, tier: 'slow' }, { dev: 'oldmac02', role: 'device', mem: 700, tier: 'slow' }], true);
const vis = await get(d, { dev: 'visitor1', role: 'visitor' });
check(vis.crew === 'net-2', `an asker goes to the slower crew; the fast one stays for fast contributors (${vis.crew}: ${vis.why})`);
// 6. (11-28 live) Cloudflare puts the directory to sleep between requests: it wakes up knowing the crews
d = makeDir();
await report(d, 'net', [{ dev: 'macbook1', role: 'device', mem: 700 }, { dev: 'pcdesk1', role: 'device', mem: 700 }], true);
const woke = makeDir(d._store);
const after = (await (await woke.fetch(new Request('https://dir/crews'))).json()).crews;
check(after.some((c) => c.crew === 'net' && c.devices === 2), `a directory that slept still knows the crews (${after.length} crew)`);
// 12-01 (live: an iPhone pressing Contribute was moved into an empty leftover crew, alone): with a
// crew answering, a phone-sized device joins it, and an empty crew never counts as forming
d = makeDir();
await report(d, 'net', [{ dev: 'pc1', role: 'device', mem: 700, tier: 'fast' }, { dev: 'mac1', role: 'device', mem: 700, tier: 'slow' }], true);
await report(d, 'net-9', [], false);
const ph1 = await get(d, { dev: 'iphone1', role: 'device', mem: 200, tier: 'fast' });
check(ph1.crew === 'net', `a phone-sized device joins the crew that answers, not an empty one (${ph1.crew}: ${ph1.why})`);
const ph2 = await (await d.fetch(new Request('https://dir/crew?' + new URLSearchParams({ dev: 'iphone2', role: 'device', mem: 4096, tier: 'fast', phone: '1' })))).json();
check(ph2.crew === 'net', `a phone offering 4 GB still helps the crew that answers (${ph2.crew}: ${ph2.why})`);
console.log(fails ? `${fails} FAILED` : 'DIRECTORY: ALL PASS');
process.exit(fails ? 1 : 0);
