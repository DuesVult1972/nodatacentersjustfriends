// The meeting point (Decision #184): the one always-reachable place devices find each
// other. Runs on Cloudflare's edge: a Worker (page + invite gate) and ONE Durable Object
// (single copy, single writer) that passes WebRTC offers between devices, keeps the host's
// small records, and holds the HOST LEASE: exactly one device hosts at a time.
//
// It does no AI work and never sees prompts or answers. Device-to-device traffic goes over
// WebRTC; the relay channel here is only the fallback for devices that can't link directly
// (and for the Python host during the move to the page host).
//
// Wire (JSON text frames on /meet):
//   device -> meet  caps{caps} · candidate{score} · renew{epoch} · release{epoch}
//                   rtc{to,...} · records_get · records_put{epoch,data}
//   meet -> device  welcome{dev,host,code,peers?} · host{dev,epoch} · renewed{epoch,ttl_ms}
//                   not_host{epoch} · handover{to} · rtc{from,...} · records{data}
//                   peer{dev,caps,code,state} (to the host only) · reload{why} · move{crew}
//   (11-27 crews) device -> meet  status{ready,inFlight,work,served} (host) · role{role,mem}
//   connect: /meet?crew=<id>&dev&code&name&role&mem  (directory picks the crew: GET /crew)
// Binary frames are relayed: [u8 n][n bytes target dev][payload] -> target gets
//   [u8 n][n bytes sender dev][payload].

import { models, modelKey, originFor, crewSlug, CREW_ID, stamp, stale } from './models.js';
import { Directory } from './directory.js';
export { Directory };

// timings (env overrides them for the simulator/tests)
const DEFAULTS = {
  TTL_MS: 15000,               // a lease not renewed for this long is free
  GATHER_MS: 4000,             // first election: wait this long for candidates to speak up
  // 12-01 (live: the lease went PC -> Mac -> PC during one iPad Deep Brief, each move reloading
  // the whole crew, and the crew ran 3x slower under the "better" Mac): a working host is moved
  // only for a device at least twice as good, and only after 5 quiet minutes. A host that is
  // gone or keeps missing renewals still moves at once (lease expiry, benching).
  MARGIN: 1.0,                 // a challenger must beat the host by 100%...
  HOLD_MS: 180000,             // ...for 3 minutes before the lease moves (no flapping)
  DRAIN_MS: 120000,            // a host asked to hand over gets this long to release
  QUIET_MS: 300000,            // ...counted only once nobody has asked anything for this long
  BUSY_CAP_MS: 3600000,        // a host busy longer than this hands over anyway
  TICK_MS: 10000,              // 11-28: was 2 s (Cloudflare's free daily operation limit ran out)
  REPORT_MS: 30000,            // how often a crew tells the directory who is in it (at once on joins/leaves/ready)
};

// 11-27 (crews): pages from the Python site (/p) ask the directory from another origin
const CORS_OK = /^https:\/\/(www\.)?nodatacentersjustfriends\.com$|^https:\/\/[a-z0-9-]+\.workers\.dev$|^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/;
// one directory per model (11-27, checklist "scale to 100,000+ devices"): crews of different
// models never share a directory object. The first model keeps the original one.
// speed pools (11-27, Butch: "slow devices get pooled with slow devices, fast with fast")
// friends-only crews (11-27, docs/PRIVACY.md): p_<16 hex>, derived from a code only members know
const isPrivate = (crew) => /^p_[0-9a-f]{16}$/.test(crew || '');
const tierOf = (t) => (t === 'fast' || t === 'slow' ? t : '');
export const dirName = (model) => (!model || model === 'default' ? 'directory' : 'directory:' + String(model).slice(0, 80));

// the page's own code files are plain client code (no secrets, no compute) and load without
// the invite: some iPhones' Safari does not send the cookie on module imports (11-22)
const OPEN = ['/static/', '/hub/', '/kit/', '/install/', '/favicon.ico', '/shader.js', '/scout/tokenizer.js', '/healthz', '/about'];

// model files the page needs, passed through to FILES_ORIGIN (Butch's host today; any file
// store later). Only these: the host's other routes (jobs, admin) are never reachable here.
const FILES_GET = ['/host/model', '/host/edges', '/host/edges/meta', '/host/tokenizer.json', '/shard', '/shard/head',
                   '/scout/local/info', '/scout/tokenizer.json', '/scout/tokenizer.js', '/diag/report'];
const FILES_POST = ['/device/identify'];

const STATIC_FILES = new Set(['/host/model', '/host/tokenizer.json', '/host/edges/meta', '/scout/tokenizer.json', '/scout/tokenizer.js']);
async function passThrough(req, env, url) {
  const ok = req.method === 'GET' ? FILES_GET.includes(url.pathname) : req.method === 'POST' && FILES_POST.includes(url.pathname);
  if (!ok) return null;
  // 11-27 (backup): the main model's small files are served from here first; the old host only
  // if they're missing (another model, or not exported)
  const main = !url.searchParams.get('model') || url.searchParams.get('model') === 'default';
  // 11-28: Scout (the small model a capable device runs itself) from the site's own copy, cut
  // by scripts/make_scout.py into pieces under 25 MiB and stitched back here
  // tests (FILES_FROM_ORIGIN=1): every model file comes from the test file server, never the
  // site's own copies of the real models (11-28: a browser test ran the real 30B)
  const fromOrigin = env.FILES_FROM_ORIGIN === '1';
  const scoutRes = fromOrigin ? null : await scoutFile(req, url, env);
  if (scoutRes) return scoutRes;
  // a layer's manifest (size, checksum, layout), saved from the old host: one layer at a time
  if (!fromOrigin && req.method === 'GET' && url.pathname === '/shard' && url.searchParams.get('meta') === '1' && env.ASSETS) {
    const a = +url.searchParams.get('start'), b = +url.searchParams.get('end');
    const m = url.searchParams.get('model') || env.MAIN_SHARD_MODEL || 'Qwen3-30B-A3B-2507-AWQ';
    if (b === a + 1 && /^[A-Za-z0-9._-]{1,80}$/.test(m)) {
      const r = await env.ASSETS.fetch(new Request(new URL(`/shardmeta/${m}/${a}.json`, url.origin), { method: 'GET' }));
      if (r.ok) { const out = new Response(r.body, r); out.headers.set('Content-Type', 'application/json'); return out; }
    }
  }
  if (!fromOrigin && req.method === 'GET' && main && STATIC_FILES.has(url.pathname) && env.ASSETS) {
    const r = await env.ASSETS.fetch(new Request(new URL(url.pathname, url.origin), { method: 'GET' }));
    if (r.ok) {
      const out = new Response(r.body, r);
      out.headers.set('Content-Type', url.pathname.endsWith('.js') ? 'text/javascript' : 'application/json');
      return out;
    }
  }
  // another model's files come from its own origin (?model=<name>; /shard names it already)
  const origin = originFor(env, url.searchParams.get('model'));
  if (!origin) return null;
  const to = new URL(url.pathname + url.search, origin);
  to.searchParams.delete('token');
  if (url.pathname.startsWith('/host/')) to.searchParams.delete('model');
  const h = new Headers();
  for (const k of ['Content-Type', 'Range', 'Accept']) if (req.headers.get(k)) h.set(k, req.headers.get(k));
  if (env.FILES_TOKEN) h.set('X-NDC-Token', env.FILES_TOKEN);
  const res = await fetch(to, { method: req.method, headers: h, body: req.method === 'POST' ? req.body : undefined });
  return new Response(res.body, { status: res.status, headers: res.headers });
}

// 11-29 (Butch): read a web page someone pasted into their question: the page's readable text
// (no scripts, styles, menus), so the crew can use it. Public http(s) pages only, ~3 MB, 10 s.
// The site sees which page was asked for, never the question.
async function readPage(target) {
  let u;
  try { u = new URL(target); } catch (e) { return Response.json({ error: 'not a web address' }, { status: 400 }); }
  const host = u.hostname.toLowerCase();
  if (!/^https?:$/.test(u.protocol) || host === 'localhost' || host.endsWith('.local') || host.endsWith('.internal')
      || /^(127\.|10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.|0\.|\[)/.test(host))
    return Response.json({ error: 'only public web pages' }, { status: 400 });
  let res;
  try {
    res = await fetch(u.href, { headers: { 'User-Agent': 'Mozilla/5.0 (compatible; NoDataCentersJustFriends page reader)', Accept: 'text/html,text/plain;q=0.9,*/*;q=0.5' },
                                redirect: 'follow', signal: AbortSignal.timeout(10000) });
  } catch (e) { return Response.json({ error: 'could not reach that page' }, { status: 502 }); }
  if (!res.ok) return Response.json({ error: `that page answered ${res.status}` }, { status: 502 });
  const type = res.headers.get('Content-Type') || '';
  if (+(res.headers.get('Content-Length') || 0) > 3e6) return Response.json({ error: 'that page is too big' }, { status: 413 });
  let title = '', text = '', skip = 0;
  if (/text\/plain/.test(type)) text = (await res.text()).slice(0, 60000);
  else if (/html/.test(type)) {
    const parts = [];
    const rw = new HTMLRewriter()
      .on('script, style, noscript, nav, footer, header, svg, form, iframe', { element(el) { skip++; el.onEndTag(() => { skip--; }); } })
      .on('title', { text(t) { if (title.length < 200) title += t.text; } })
      .on('p, li, h1, h2, h3, h4, td, th, pre, blockquote, article, section, div', { element() { parts.push('\n'); } })
      .on('body', { text(t) { if (!skip && parts.length < 40000) parts.push(t.text); } });
    await rw.transform(res).text();
    text = parts.join('').replace(/[ \t\r\f\v]+/g, ' ').replace(/\n\s*\n+/g, '\n\n').trim().slice(0, 60000);
  } else return Response.json({ error: 'that link is not a web page' }, { status: 415 });
  return Response.json({ url: res.url || u.href, title: title.trim().replace(/\s+/g, ' '), text, chars: text.length },
                       { headers: { 'Cache-Control': 'no-store' } });
}

const SCOUT_MODEL = 'Qwen3-1.7B';
async function scoutFile(req, url, env) {
  if (req.method !== 'GET' || !env.ASSETS) return null;
  const asset = (p) => env.ASSETS.fetch(new Request(new URL(p, url.origin), { method: 'GET' }));
  const asJson = (r) => { const o = new Response(r.body, r); o.headers.set('Content-Type', 'application/json'); o.headers.set('Cache-Control', 'no-store'); return o; };
  if (url.pathname === '/scout/local/info') {
    const r = await asset('/scout/info.json');
    return r.ok ? asJson(r) : null;
  }
  const m = url.searchParams.get('model');
  if (m !== SCOUT_MODEL) return null;
  let kind = null, meta = null;
  if (url.pathname === '/shard/head') { kind = 'head'; meta = '/scout/head.json'; }
  else if (url.pathname === '/shard') {
    const a = +url.searchParams.get('start'), b = +url.searchParams.get('end');
    if (!(Number.isInteger(a) && b === a + 1 && a >= 0 && a < 200)) return new Response('Scout comes one layer at a time', { status: 400 });
    kind = `layer${a}`; meta = `/scout/layers/${a}.json`;
  }
  if (!kind) return null;
  const mr = await asset(meta);
  if (!mr.ok) return null;
  if (url.searchParams.get('meta') === '1') return asJson(mr);
  const man = await mr.json();
  // stream the pieces in order, one at a time
  const n = man.parts;
  const { readable, writable } = new FixedLengthStream(man.bytes);
  (async () => {
    try {
      for (let i = 0; i < n; i++) {
        const r = await asset(`/scout/parts/${kind}.${String(i).padStart(2, '0')}.bin`);
        if (!r.ok) throw new Error('missing piece ' + i);
        await r.body.pipeTo(writable, { preventClose: true });
      }
      await writable.close();
    } catch (e) { try { await writable.abort(e); } catch (e2) {} }
  })();
  return new Response(readable, { headers: { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' } });
}

function token(req, url) {
  const q = url.searchParams.get('token');
  if (q) return norm(q);
  const h = req.headers.get('X-NDC-Token');
  if (h) return norm(h);
  const m = /(?:^|;\s*)ndc_token=([^;]+)/.exec(req.headers.get('Cookie') || '');
  return m ? norm(decodeURIComponent(m[1])) : '';
}
const norm = (t) => String(t).trim().toLowerCase().replace(/[\s_]+/g, '-');

function same(a, b) {               // constant-time compare
  if (a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}

// 11-27 (Butch: "point domain"): on the main domain the new page answers at the address and
// for everything it needs; every other path still goes to the old host behind the tunnel, so
// pages already open on the old site keep working until they reload onto the new one
const OURS_EXACT = new Set(['/', '/index.html', '/invite', '/invite.html', '/network', '/network.html', '/shader.js', '/healthz', '/diag', '/read', '/profile', '/leaderboard',
                            '/meet', '/crew', '/crews', '/stats', '/models', '/scout/tokenizer.js', '/rows']);
const OURS_PREFIX = ['/static/', '/hub/', '/kit/', '/install/'];
// 12-01 (Butch: "if huggyface rate limits us so often we need a better plan A"): the exact word rows
// a phone needs (rare words; each real one hidden among decoys) come through here, kept in
// Cloudflare's cache for a year, so Hugging Face sees one client fetching each row once, not every
// household. Up to 16 rows per request (one request per step; the free plan's request count
// stays small). Nothing is logged; the rows asked for are the same ones Hugging Face saw before.
const ROWS_MAX = 16;
const recipes = new Map();
async function rowsFor(req, env, url, ctx) {
  const b = await req.json().catch(() => null);
  const model = String((b && b.model) || ''), side = b && b.side, ids = b && b.ids;
  if (!/^[A-Za-z0-9._-]{1,80}$/.test(model) || !['head', 'embed'].includes(side) || !Array.isArray(ids) || !ids.length || ids.length > ROWS_MAX)
    return Response.json({ error: 'bad request' }, { status: 400 });
  let rec = recipes.get(model);
  if (!rec) {
    const r = env.ASSETS ? await env.ASSETS.fetch(new Request(new URL(`/hub/${encodeURIComponent(model)}/edges.json`, url.origin))) : null;
    if (!r || !r.ok) return Response.json({ error: 'unknown model' }, { status: 404 });
    rec = await r.json();
    let at = 0; rec.segs = rec.parts.map(([fi, s0, e, op]) => { const len = op === 1 ? (e - s0) * 2 : e - s0; const g = { fi, s: s0, op, a0: at, a1: at + len }; at += len; return g; });
    recipes.set(model, rec);
  }
  const M = rec.meta, rowBytes = M.hidden * 2, off = side === 'head' ? M.head[0] : M.embed && M.embed[0];
  if (off == null || (side === 'embed' && M.tied)) return Response.json({ error: 'no such rows' }, { status: 400 });
  if (!ids.every((id) => Number.isInteger(id) && id >= 0 && id < M.vocab)) return Response.json({ error: 'bad row' }, { status: 400 });
  const cache = caches.default;
  const out = new Uint8Array(ids.length * rowBytes);
  try {
    await Promise.all(ids.map(async (id, i) => {
      const key = new Request(`https://rows.ndcjf/${encodeURIComponent(model)}/${rec.rev}/${side}/${id}`);
      let hit = await cache.match(key);
      if (hit) { out.set(new Uint8Array(await hit.arrayBuffer()), i * rowBytes); return; }
      const a = off + id * rowBytes, g = rec.segs.find((x) => x.op === 0 && a >= x.a0 && a + rowBytes <= x.a1);
      if (!g) throw new Error('row not in the recipe');
      const start = g.s + a - g.a0;
      const r = await fetch(`https://huggingface.co/${rec.repo}/resolve/${rec.rev}/${rec.files[g.fi]}`, { headers: { Range: `bytes=${start}-${start + rowBytes - 1}` } });
      if (r.status !== 206) throw new Error('Hugging Face: HTTP ' + r.status);
      const buf = await r.arrayBuffer();
      if (buf.byteLength !== rowBytes) throw new Error('short row');
      out.set(new Uint8Array(buf), i * rowBytes);
      ctx.waitUntil(cache.put(key, new Response(buf, { headers: { 'Cache-Control': 'public, max-age=31536000, immutable' } })));
    }));
  } catch (e) { return Response.json({ error: String(e.message || e) }, { status: 502 }); }
  return new Response(out, { headers: { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' } });
}
const ours = (path) => OURS_EXACT.has(path) || OURS_PREFIX.some((p) => path.startsWith(p)) || FILES_GET.includes(path) || FILES_POST.includes(path);

export default {
  async fetch(req, env, ctx) {
    const url = new URL(req.url);
    const path = url.pathname;
    // 11-27 (old host retired): open pages of the old app ask "has the code changed?" when they
    // lose their host; the answer is yes, so they reload onto the new app. Its old connection
    // path and page paths go to the new app.
    if (env.OLD_RETIRED === '1' && env.MAIN_HOST && (url.hostname === env.MAIN_HOST || url.hostname === 'www.' + env.MAIN_HOST)) {
      if (path === '/friends/status') return Response.json({ code: 'pagehost-' + (env.CODE_VERSION || ''), retired: true }, { headers: { 'Cache-Control': 'no-store' } });
      if (path === '/status') return Response.json({ code: 'pagehost-' + (env.CODE_VERSION || ''), retired: true });
      if (path === '/ws') return new Response('the old host is retired: reload the page', { status: 503 });
      if (path === '/worker' || path === '/p' || path === '/p/' || path === '/friends') return Response.redirect(new URL('/' + url.search, url.origin), 302);
    }
    if (env.MAIN_HOST && env.OLD_RETIRED !== '1' && (url.hostname === env.MAIN_HOST || url.hostname === 'www.' + env.MAIN_HOST) && !ours(path)) {
      const res = await fetch(req);      // the old host (the tunnel), unchanged
      if (res.webSocket || res.status === 101) return res;
      const r = new Response(res.body, res);
      r.headers.set('x-ndcjf-route', 'old-host');
      return r;
    }
    if (path === '/healthz') return new Response('ok');
    const open = OPEN.some((p) => path.startsWith(p));
    const tok = token(req, url);
    const good = !!tok && same(tok, norm(env.INVITE || ''));
    if (!open && !good) {
      if (req.headers.get('Upgrade') === 'websocket') return new Response('you need an invite', { status: 401 });
      if (path === '/' || path === '/worker') return env.ASSETS.fetch(new Request(new URL('/invite', url), req));
      return Response.json({ error: 'you need an invite link' }, { status: 401 });
    }
    if (path === '/meet') {
      if (req.headers.get('Upgrade') !== 'websocket') return new Response('websocket only', { status: 426 });
      // each crew is its own meeting point; no crew named = the first crew (older pages)
      const crew = url.searchParams.get('crew') || crewSlug(modelKey(env, url.searchParams.get('model')));
      if (!CREW_ID.test(crew)) return new Response('bad crew', { status: 400 });
      return env.MEET.get(env.MEET.idFromName(crew)).fetch(stamp(req, env));
    }
    if (path === '/diag' && env.DIR) {                 // 11-27: pages report what they're doing
      // 12-01 (alpha prep; audit item 2): anyone with the invite may send their page's report
      // (small), but only the owner reads them: reports carry device names and what each did
      let body;
      if (req.method === 'POST') {
        body = await req.text();
        if (body.length > 64000) return Response.json({ error: 'report too big' }, { status: 413 });
      } else if (!env.DIAG_KEY || !same(req.headers.get('X-Diag-Key') || '', env.DIAG_KEY)) {
        return Response.json({ error: 'owner only' }, { status: 403 });
      }
      return env.DIR.get(env.DIR.idFromName(dirName('default'))).fetch(stamp(new Request('https://dir/diag', { method: req.method, body }), env));
    }
    if (path === '/rows' && req.method === 'POST') return rowsFor(req, env, url, ctx);
    if (path === '/read' && req.method === 'GET') return readPage(url.searchParams.get('url') || '');
    if (path === '/profile' && req.method === 'POST' && env.DIR) {
      return env.DIR.get(env.DIR.idFromName(dirName('default'))).fetch(stamp(new Request('https://dir/profile', { method: 'POST', body: await req.text() }), env));
    }
    if (path === '/leaderboard' && req.method === 'GET' && env.DIR) {
      const q = new URLSearchParams({ dev: (url.searchParams.get('dev') || '').slice(0, 40) });
      return env.DIR.get(env.DIR.idFromName(dirName('default'))).fetch(stamp(new Request('https://dir/leaderboard?' + q), env));
    }
    if ((path === '/crew' || path === '/crews' || path === '/stats') && req.method === 'GET' && env.DIR) {
      const model = modelKey(env, url.searchParams.get('model'));
      const q = new URLSearchParams(url.search); q.set('model', model); q.delete('token');
      // 11-28 (Cloudflare's free daily operation limit ran out): pages ask for /crews every few
      // seconds; the answer is kept at the edge for 15 s, so most never reach a meeting point
      let cacheKey = null;
      if (path === '/crews' && req.method === 'GET' && +(env.CREWS_CACHE_S ?? 15) > 0 && typeof caches !== 'undefined' && caches.default) {
        cacheKey = new Request(`https://crews-cache.ndc/${encodeURIComponent(model)}/${env.CODE_VERSION || ''}`);
        const hit = await caches.default.match(cacheKey);
        if (hit) {
          const r0 = new Response(hit.body, { headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' } });
          const o0 = req.headers.get('Origin') || '';
          if (CORS_OK.test(o0)) r0.headers.set('Access-Control-Allow-Origin', o0);
          return r0;
        }
      }
      const res = await env.DIR.get(env.DIR.idFromName(dirName(model))).fetch(stamp(new Request(new URL(path + '?' + q, 'https://dir'), req), env));
      // each crew's meeting point gets a stamped nudge (only on a cache miss: at most every 15 s),
      // so one left on old code by a deploy restarts soon (connected pages never make it a new
      // request on their own)
      if (path === '/crews' && res.ok) {
        const text = await res.text();
        if (cacheKey) { const c = new Response(text, { headers: { 'Content-Type': 'application/json', 'Cache-Control': `public, max-age=${+(env.CREWS_CACHE_S ?? 15)}` } }); ctx && ctx.waitUntil && ctx.waitUntil(caches.default.put(cacheKey, c)); }
        try {
          const nudge = (JSON.parse(text).crews || []).map((c) => env.MEET.get(env.MEET.idFromName(c.crew)).fetch(stamp(new Request('https://meet/nudge'), env)).catch(() => {}));
          if (ctx && ctx.waitUntil) ctx.waitUntil(Promise.all(nudge));
        } catch (e) {}
        const r2 = new Response(text, res);
        const o2 = req.headers.get('Origin') || '';
        if (CORS_OK.test(o2)) r2.headers.set('Access-Control-Allow-Origin', o2);
        r2.headers.set('Cache-Control', 'no-store');
        return r2;
      }
      const r = new Response(res.body, res);
      const o = req.headers.get('Origin') || '';
      if (CORS_OK.test(o)) r.headers.set('Access-Control-Allow-Origin', o);
      r.headers.set('Cache-Control', 'no-store');
      return r;
    }
    if (path === '/models' && req.method === 'GET' && env.DIR) {
      // every model, with what its crews have and how many people ask it (deploy by demand)
      const list = [];
      for (const [model, m] of Object.entries(models(env))) {
        let crews = [];
        try { crews = (await (await env.DIR.get(env.DIR.idFromName(dirName(model))).fetch('https://dir/crews')).json()).crews || []; } catch (e) {}
        const devices = crews.reduce((a, c) => a + c.devices, 0);
        const askers = crews.reduce((a, c) => a + c.visitors + (c.host ? c.host.inFlight : 0), 0);
        const ready = crews.filter((c) => c.host && c.host.ready).length;
        const need = crews.length ? crews[0].need_mb : null;
        list.push({ model, label: m.label, crews: crews.length, ready, devices, askers, need_mb: need,
                    needs_devices: askers > 0 && (!ready || crews.every((c) => c.mem_mb < c.need_mb || (c.host && c.host.inFlight >= 4))) });
      }
      const r = Response.json({ models: list });
      const o = req.headers.get('Origin') || '';
      if (CORS_OK.test(o)) r.headers.set('Access-Control-Allow-Origin', o);
      return r;
    }
    const passed = await passThrough(req, env, url);
    if (passed) return passed;
    const res = await env.ASSETS.fetch(req);
    if (good && url.searchParams.get('token')) {      // remember the invite on this browser
      const r = new Response(res.body, res);
      r.headers.append('Set-Cookie', `ndc_token=${encodeURIComponent(tok)}; Path=/; Max-Age=31536000; Secure; SameSite=Lax`);
      return r;
    }
    return res;
  },
};

export class Meet {
  constructor(ctx, env) {
    this.ctx = ctx;
    this.env = env;
    this.cfg = Object.fromEntries(Object.entries(DEFAULTS).map(([k, v]) => [k, Number(env[k] ?? v)]));
    this.lease = null;          // {holder, epoch, expires, since, handover:{to, by}}
    // kept in storage, not memory: the object may sleep between ticks (hibernation)
    this.ready = ctx.blockConcurrencyWhile(async () => {
      this.lease = (await ctx.storage.get('lease')) || null;
      this.epoch = (await ctx.storage.get('epoch')) || 0;
      this.firstCandidateAt = (await ctx.storage.get('firstCandidateAt')) || 0;
      this.challenger = (await ctx.storage.get('challenger')) || null;
      this.crew = (await ctx.storage.get('crew')) || 'net';
      this.model = (await ctx.storage.get('model')) || 'default';
    });
    this.hostStatus = null;     // {ready, inFlight} from the host page (for the directory)
    this.reportedAt = 0;
  }

  // -- connections -----------------------------------------------------------
  async fetch(req) {
    if (stale(req, this.env)) {
      for (const w of this.ctx.getWebSockets()) { try { w.close(1012, 'the meeting point is restarting on new code'); } catch (e) {} }
      this.ctx.abort('stale code: restarting on the new version');
    }
    await this.ready;
    const url = new URL(req.url);
    if (url.pathname === '/nudge') return new Response('ok');      // a version check only
    const dev = (url.searchParams.get('dev') || '').slice(0, 40);
    if (!/^[A-Za-z0-9_-]{4,40}$/.test(dev)) return new Response('bad device id', { status: 400 });
    const code = (url.searchParams.get('code') || '').slice(0, 40);
    const ownerKey = url.searchParams.get('owner') || '';
    const model = modelKey(this.env, url.searchParams.get('model'));
    const crew = url.searchParams.get('crew') || crewSlug(model);
    if (CREW_ID.test(crew) && crew !== this.crew) { this.crew = crew; await this.ctx.storage.put('crew', crew); }
    if (model !== this.model) { this.model = model; await this.ctx.storage.put('model', model); }
    const role = url.searchParams.get('role') === 'device' ? 'device' : url.searchParams.get('role') === 'visitor' ? 'visitor' : '';
    const mem = Math.max(0, Math.min(1e6, +url.searchParams.get('mem') || 0));
    const tier = tierOf(url.searchParams.get('tier'));
    const owner = !!ownerKey && !!this.env.OWNER_KEY && same(ownerKey, this.env.OWNER_KEY);
    for (const old of this.ctx.getWebSockets(dev)) {    // same device again: the new tab wins
      try { old.close(4000, 'replaced by a newer connection'); } catch (e) {}
    }
    const pair = new WebSocketPair();
    const [client, server] = Object.values(pair);
    this.ctx.acceptWebSocket(server, [dev]);
    this.dirty = true;
    server.serializeAttachment({ dev, code, owner, role, mem, tier, caps: null, score: 0, scoreAt: 0, joined: Date.now(),
                                 name: (url.searchParams.get('name') || '').slice(0, 40) });
    const deployed = this.env.CODE_VERSION || '';
    if (deployed && code && code !== deployed) {
      server.send(JSON.stringify({ op: 'reload', why: 'the site has newer code', code: deployed }));
    }
    server.send(JSON.stringify({ op: 'welcome', dev, code: deployed, host: this.hostInfo(), bin_relay: 1 }));
    this.toHost({ op: 'peer', dev, code, owner, state: 'joined', name: server.deserializeAttachment().name });
    await this.tickSoon();
    return new Response(null, { status: 101, webSocket: client });
  }

  async webSocketMessage(ws, msg) {
    await this.ready;
    const me = ws.deserializeAttachment();
    if (typeof msg !== 'string') return this.relay(ws, me, msg);
    let m;
    try { m = JSON.parse(msg); } catch (e) { return; }
    const now = Date.now();
    switch (m.op) {
      case 'caps':
        me.caps = m.caps && typeof m.caps === 'object' ? m.caps : null;
        ws.serializeAttachment(me);
        this.toHost({ op: 'peer', dev: me.dev, code: me.code, owner: me.owner, caps: me.caps, state: 'caps', name: me.name });
        return;
      case 'candidate': {
        let s = Math.max(0, Math.min(1e6, Number(m.score) || 0));
        // 11-27 (docs/PRIVACY.md): the host reads questions as plain text. HOST_TRUST=owner:
        // only the owner's machines may host public crews; in a friends-only crew every
        // member is trusted (they share the code)
        if (this.env.HOST_TRUST === 'owner' && !me.owner && !isPrivate(this.crew)) s = 0;
        if (s > 0 && !me.score) me.scoreAt = now;
        me.score = s;
        ws.serializeAttachment(me);
        if (s > 0 && !this.firstCandidateAt) {
          this.firstCandidateAt = now;
          await this.ctx.storage.put('firstCandidateAt', now);
        }
        return this.tickSoon();
      }
      case 'renew': {
        const L = this.lease;
        if (L && L.holder === me.dev && m.epoch === L.epoch) {
          L.expires = now + this.cfg.TTL_MS;
          await this.ctx.storage.put('lease', L);
          ws.send(JSON.stringify({ op: 'renewed', epoch: L.epoch, ttl_ms: this.cfg.TTL_MS }));
        } else {
          ws.send(JSON.stringify({ op: 'not_host', epoch: L ? L.epoch : 0, host: this.hostInfo() }));
        }
        return;
      }
      case 'release': {
        const L = this.lease;
        if (L && L.holder === me.dev && m.epoch === L.epoch) {
          me.score = 0;                       // it stepped down: not picked again right away
          ws.serializeAttachment(me);
          await this.grant(this.best(me.dev, L.handover && L.handover.to), 'handed over');
        }
        return;
      }
      case 'rtc': {
        const to = String(m.to || '').slice(0, 40);
        const sdp = typeof m.sdp === 'string' ? m.sdp : '';
        if (!to || sdp.length > 20000) return;
        const out = { ...m, op: 'rtc', from: me.dev };
        delete out.to;
        for (const t of this.ctx.getWebSockets(to)) t.send(JSON.stringify(out));
        return;
      }
      case 'relay': case 'relay_open': case 'relay_ok': {   // 11-27: links relayed through here when a direct one can't open
        const to = String(m.to || '').slice(0, 40);
        if (!to || !/^[A-Za-z0-9_.:-]{1,80}$/.test(String(m.sid || '')) || (typeof m.d === 'string' && m.d.length > 1400000)) return;
        const out = { ...m, from: me.dev };
        delete out.to;
        const msg = JSON.stringify(out);
        for (const t of this.ctx.getWebSockets(to)) t.send(msg);
        return;
      }
      case 'ban': {                  // 11-27: the host caught a device's math wrong; every later host knows
        const L = this.lease;
        if (!L || L.holder !== me.dev || !/^[A-Za-z0-9_-]{4,40}$/.test(m.dev || '') || m.dev === me.dev) return;
        const bans = (await this.ctx.storage.get('bans')) || {};
        const now2 = Date.now();
        for (const [d, until] of Object.entries(bans)) if (until < now2) delete bans[d];
        bans[m.dev] = now2 + Math.min(7 * 864e5, Math.max(60000, +m.ms || 864e5));
        await this.ctx.storage.put('bans', bans);
        this.toHost({ op: 'bans', bans });
        return;
      }
      case 'status': {               // the host: is its crew answering, how busy (11-27, crews)
        const L = this.lease;
        if (L && L.holder === me.dev) {
          const names = new Map(this.peers().map((p) => [p.dev, String(p.name || '').slice(0, 40)]));
          const gear = Array.isArray(m.gear) ? m.gear.slice(0, 40).map((g) => ({
            dev: String(g.dev || '').slice(0, 40), name: names.get(String(g.dev || '')) || 'a device', host: !!g.host,
            layers: Array.isArray(g.layers) ? g.layers.slice(0, 2).map((x) => +x || 0) : null, state: g.state === 'serving' ? 'serving' : 'standby',
            kind: g.kind ? String(g.kind).slice(0, 24) : null, ms_per_layer: +g.ms_per_layer || null, memory_mb: +g.memory_mb || null,
            progress: g.progress && +g.progress.total > 0 ? { got: Math.max(0, +g.progress.got || 0), total: +g.progress.total, rate: Math.max(0, +g.progress.rate || 0) } : null })) : null;
          if (!this.hostStatus || this.hostStatus.ready !== !!m.ready) { this.dirty = true; this.tickSoon(); }   // ready flips are reported at once
          this.hostStatus = { ready: !!m.ready, inFlight: Math.max(0, +m.inFlight || 0), at: now, gear, phase: String(m.phase || '').slice(0, 120) };
          if (this.hostStatus.inFlight > 0) this.hostBusyAt = now;     // 12-01: a Deep Brief has gaps between waves
          // the work each device did, counted by the host (contribution credit, 11-27)
          this.work = this.work || { devs: {}, served: 0 };
          if (m.work && typeof m.work === 'object') {
            for (const [dev, w] of Object.entries(m.work).slice(0, 500)) {
              if (!/^[A-Za-z0-9_-]{4,40}$/.test(dev) || !w) continue;
              const t = this.work.devs[dev] || (this.work.devs[dev] = { words: 0, layer_words: 0 });
              t.words += Math.max(0, Math.min(1e5, +w.words || 0));
              t.layer_words += Math.max(0, Math.min(1e7, +w.layer_words || 0));
            }
          }
          this.work.served += Math.max(0, Math.min(1e5, +m.served || 0));
        }
        return;
      }
      case 'role': {                 // a visitor pressed Contribute (or a device stopped)
        me.role = m.role === 'device' ? 'device' : 'visitor';
        me.mem = Math.max(0, Math.min(1e6, +m.mem || me.mem || 0));
        if (m.tier) me.tier = tierOf(m.tier);
        ws.serializeAttachment(me);
        this.dirty = true;
        return;
      }
      case 'records_get':
        ws.send(JSON.stringify({ op: 'records', data: (await this.ctx.storage.get('records')) || {} }));
        return;
      case 'records_put': {
        const L = this.lease;                 // only the current host writes (fenced by epoch)
        if (!L || L.holder !== me.dev || m.epoch !== L.epoch) {
          ws.send(JSON.stringify({ op: 'not_host', epoch: L ? L.epoch : 0, host: this.hostInfo() }));
          return;
        }
        const data = m.data && typeof m.data === 'object' ? m.data : {};
        if (JSON.stringify(data).length > 1_500_000) return;
        await this.ctx.storage.put('records', data);
        return;
      }
      default:
        return;
    }
  }

  async webSocketClose(ws) {
    await this.ready;
    const me = ws.deserializeAttachment();
    this.toHost({ op: 'peer', dev: me.dev, state: 'left' });
    this.dirty = true;
    await this.tickSoon();
  }

  async webSocketError(ws) { return this.webSocketClose(ws); }

  // 12-02: a relayed link's binary messages as raw bytes ([to length][to][sid length][sid][bytes];
  // the receiver gets the sender's id in place of "to"). A page still on older code (mid-deploy)
  // gets the old form: base64 inside a JSON relay message.
  relay(ws, me, buf) {
    const b = new Uint8Array(buf);
    if (b.length < 3 || b.length > 1100000) return;
    const n = b[0];
    if (n === 0 || 2 + n > b.length) return;
    const to = new TextDecoder().decode(b.subarray(1, 1 + n));
    const sn = b[1 + n];
    if (sn === 0 || 2 + n + sn > b.length) return;
    const sid = new TextDecoder().decode(b.subarray(2 + n, 2 + n + sn));
    if (!/^[A-Za-z0-9_.:-]{1,80}$/.test(sid)) return;
    const from = new TextEncoder().encode(me.dev);
    const rest = b.subarray(1 + n);                         // [sid length][sid][bytes]
    const out = new Uint8Array(1 + from.length + rest.length);
    out[0] = from.length;
    out.set(from, 1);
    out.set(rest, 1 + from.length);
    const deployed = this.env.CODE_VERSION || '';
    let old = null;
    for (const t of this.ctx.getWebSockets(to)) {
      const a = t.deserializeAttachment() || {};
      if (!deployed || a.code === deployed) { t.send(out); continue; }
      if (!old) {
        const body = b.subarray(2 + n + sn); let s = '';
        for (let i = 0; i < body.length; i += 0x8000) s += String.fromCharCode.apply(null, body.subarray(i, i + 0x8000));
        old = JSON.stringify({ op: 'relay', sid, b: 1, d: btoa(s), from: me.dev });
      }
      t.send(old);
    }
  }

  // -- the lease ---------------------------------------------------------------
  hostInfo() {
    const L = this.lease;
    return L && L.expires > Date.now() ? { dev: L.holder, epoch: L.epoch } : null;
  }

  peers() {
    return this.ctx.getWebSockets().map((w) => w.deserializeAttachment());
  }

  effective(p) {
    return p.score;          // 12-01 (Butch: "any device can be host, my macbook shouldnt have any special code"): no owner bonus
  }

  best(exclude, prefer) {
    let cands = this.peers().filter((p) => p.score > 0 && p.dev !== exclude);
    // 12-01 (live, right after a deploy: a page that won the lease went quiet - a closed lid or a
    // background tab Chrome slows down - let it run out every few seconds and won it straight
    // back, so the crew never formed): a host that let its lease run out twice in 5 minutes while
    // still connected sits out for 10 minutes, unless nobody else can host
    const now = Date.now(), benched = this.benched || new Map();
    const fresh = cands.filter((p) => !(benched.get(p.dev) > now));
    if (fresh.length) cands = fresh;
    if (prefer) {
      const p = cands.find((c) => c.dev === prefer);
      if (p) return p;
    }
    cands.sort((a, b) => this.effective(b) - this.effective(a) || a.joined - b.joined);
    return cands[0] || null;
  }

  async grant(p, why) {
    this.epoch += 1;
    await this.ctx.storage.put('epoch', this.epoch);
    const now = Date.now();
    this.lease = p ? { holder: p.dev, epoch: this.epoch, expires: now + this.cfg.TTL_MS, since: now, why } : null;
    await this.ctx.storage.put('lease', this.lease);
    this.hostBusyAt = 0;                 // busy belonged to the old host
    this.challenger = null;
    await this.ctx.storage.put('challenger', null);
    const msg = JSON.stringify({ op: 'host', dev: p ? p.dev : null, epoch: this.epoch, why });
    for (const w of this.ctx.getWebSockets()) w.send(msg);
    if (p) {                               // the new host gets the device list (and who is banned)
      const bans = (await this.ctx.storage.get('bans')) || {};
      if (Object.keys(bans).length) this.toHost({ op: 'bans', bans });
      for (const q of this.peers()) {
        if (q.dev !== p.dev) this.toHost({ op: 'peer', dev: q.dev, code: q.code, owner: q.owner, caps: q.caps, state: 'joined', name: q.name });
      }
    }
  }

  toHost(m) {
    const L = this.lease;
    if (!L || L.expires <= Date.now()) return;
    const s = JSON.stringify(m);
    for (const w of this.ctx.getWebSockets(L.holder)) w.send(s);
  }

  async tickSoon() {
    const at = await this.ctx.storage.getAlarm();
    if (!at || at > Date.now() + this.cfg.TICK_MS) await this.ctx.storage.setAlarm(Date.now() + 200);
  }

  async alarm() {
    await this.ready;
    const now = Date.now();
    // 11-26: a deploy must reach pages that are already connected (they only got 'reload'
    // when they joined, so a running page kept old code): tell each one once
    const deployed = this.env.CODE_VERSION || '';
    if (deployed) {
      for (const ws of this.ctx.getWebSockets()) {
        const a = ws.deserializeAttachment() || {};
        if (a.code && a.code !== deployed && a.toldReload !== deployed) {
          try { ws.send(JSON.stringify({ op: 'reload', why: 'the site has newer code', code: deployed })); } catch (e) {}
          ws.serializeAttachment({ ...a, toldReload: deployed });
        }
      }
    }
    const L = this.lease;
    const holderHere = L && this.ctx.getWebSockets(L.holder).length > 0;
    // 11-27: a host whose socket dropped keeps the lease until it runs out (at most TTL_MS):
    // a deploy closes every socket, and the host is usually back within a couple of seconds.
    // Moving the lease to whichever page reconnected first rebuilt the whole crew each time.
    const live = L && L.expires > now;
    if (!live) {
      const gathering = !L && this.firstCandidateAt && now - this.firstCandidateAt < this.cfg.GATHER_MS;
      let why = L ? (holderHere ? 'lease expired' : 'host left') : 'first host';
      if (L && L.holder && holderHere && !L.lapseCounted) {   // still connected, didn't renew
        L.lapseCounted = true;
        this.lapses = this.lapses || new Map(); this.benched = this.benched || new Map();
        const recent = (this.lapses.get(L.holder) || []).filter((t) => now - t < 300000).concat(now);
        this.lapses.set(L.holder, recent);
        if (recent.length >= 2) { this.benched.set(L.holder, now + 600000); why = 'the host kept missing its renewals'; }
      }
      const pick = this.best(null);
      if (pick && !gathering) await this.grant(pick, why);
      else if (L && !pick && (L.holder !== null)) await this.grant(null, 'no capable device');
    } else {
      // switching with conditions: a clearly better candidate for HOLD_MS -> ask the host
      // to hand over (it drains and releases); past DRAIN_MS the lease moves anyway
      const holder = this.peers().find((p) => p.dev === L.holder);
      const top = this.best(L.holder);
      const hs = holder ? this.effective(holder) : 0;
      if (top && this.effective(top) > hs * (1 + this.cfg.MARGIN)) {
        if (!this.challenger || this.challenger.dev !== top.dev) {
          this.challenger = { dev: top.dev, since: now };
          await this.ctx.storage.put('challenger', this.challenger);
        }
        // 12-01 (iPad Deep Brief): the host stepped down in the gap between two waves and the
        // whole crew reloaded mid-answer. Wait until it has been idle QUIET_MS (cap BUSY_CAP_MS).
        const quiet = !this.hostBusyAt || now - this.hostBusyAt >= this.cfg.QUIET_MS
                      || now - this.challenger.since >= this.cfg.BUSY_CAP_MS;
        if (!quiet && L.handover) { L.handover.by = Math.max(L.handover.by, now + this.cfg.DRAIN_MS); await this.ctx.storage.put('lease', L); }
        if (quiet && now - this.challenger.since >= this.cfg.HOLD_MS) {
          if (!L.handover) {
            L.handover = { to: top.dev, by: now + this.cfg.DRAIN_MS };
            await this.ctx.storage.put('lease', L);
            this.toHost({ op: 'handover', to: top.dev, drain_ms: this.cfg.DRAIN_MS });
          } else if (now >= L.handover.by) {
            await this.grant(top, 'better host (handover timed out)');
          }
        }
      } else if (this.challenger) {
        this.challenger = null;
        await this.ctx.storage.put('challenger', null);
      }
    }
    await this.report(now);
    if (this.ctx.getWebSockets().length) await this.ctx.storage.setAlarm(Date.now() + this.cfg.TICK_MS);
  }

  // 11-27 (crews): tell the directory who is here; it may move devices to another crew
  async report(now) {
    if (!this.env.DIR || (!this.dirty && now - this.reportedAt < this.cfg.REPORT_MS)) return;
    if (this.dirty && now - this.reportedAt < Math.min(3000, this.cfg.REPORT_MS)) return;          // a burst of joins: one report
    if (isPrivate(this.crew)) return;     // a friends-only crew: the directory never hears of it
    this.dirty = false;
    this.reportedAt = now;
    const L = this.lease;
    const hs = this.hostStatus && L && L.expires > now && now - this.hostStatus.at < 30000 ? this.hostStatus : null;
    const work = this.work || { devs: {}, served: 0 };
    this.work = { devs: {}, served: 0 };
    const body = { crew: this.crew, model: this.model || 'default', work: work.devs, served: work.served,
                   devices: this.peers().map((p) => ({ dev: p.dev, role: p.role || (p.score > 0 ? 'device' : 'visitor'), mem: p.mem || 0, tier: p.tier || '' })),
                   host: L && L.expires > now ? { dev: L.holder, ready: !!(hs && hs.ready), inFlight: hs ? hs.inFlight : 0,
                                                  phase: hs ? hs.phase : '', gear: hs ? hs.gear : null } : null };
    let sent = false;
    try {
      const r = await this.env.DIR.get(this.env.DIR.idFromName(dirName(this.model)))
        .fetch('https://dir/report', { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
      if (!r.ok) throw new Error('directory said ' + r.status);
      const { moves = [] } = await r.json();
      sent = true;
      for (const mv of moves) {
        if (!CREW_ID.test(mv.crew) || mv.crew === this.crew) continue;
        for (const w of this.ctx.getWebSockets(mv.dev)) w.send(JSON.stringify({ op: 'move', crew: mv.crew, why: 'this crew is merging into another' }));
      }
    } catch (e) {
      // the directory didn't get it: keep the work for the next report
      if (!sent) for (const [dev, w] of Object.entries(work.devs)) {
        const t = this.work.devs[dev] || (this.work.devs[dev] = { words: 0, layer_words: 0 });
        t.words += w.words; t.layer_words += w.layer_words;
      }
      if (!sent) this.work.served += work.served;
    }
  }
}
