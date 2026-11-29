// The site's page in the page-host world (Decision #184): open it and you can chat; press
// Contribute and this browser carries work (or hosts, if it is the most capable one here).
// Nothing to install. The meeting point and this page come from the Cloudflare Worker; model
// files come through it from wherever they are kept.
import { Contributor, privateCrewOf, newCrewCode, scoutRoute } from './contribute.mjs';
import { loadEdges, savedPhoneKit, makePhoneEdges } from './pagehost.mjs';
import { makeTokenizer, chatPrompt, promptFor } from './scout_tok.js';

const $ = (id) => document.getElementById(id);
const ICE = [{ urls: 'stun:stun.cloudflare.com:3478' }];

function deviceId() {
  let id = '';
  try { id = localStorage.getItem('qm_dev') || ''; } catch (e) {}
  if (!/^[a-z0-9]{6,20}$/.test(id)) {
    id = Math.random().toString(36).slice(2, 12);
    try { localStorage.setItem('qm_dev', id); } catch (e) {}
  }
  return id;
}

function deviceName() {
  const ua = navigator.userAgent;
  if (/iPhone/.test(ua)) return 'iPhone';
  if (/iPad/.test(ua) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua))) return 'iPad';
  if (/Android/.test(ua)) return 'Android';
  if (/Macintosh/.test(ua)) return 'Mac';
  if (/Windows/.test(ua)) return 'PC';
  return 'computer';
}

export async function main({ code = '' } = {}) {
  // remember the invite on this browser (the invite page uses it to step back in by itself)
  let invite = '';
  try { invite = new URLSearchParams(location.search).get('token') || JSON.parse(localStorage.getItem('ndc_token') || '""'); } catch (e) {}
  try { if (invite) localStorage.setItem('ndc_token', JSON.stringify(invite)); } catch (e) {}
  // 11-26: every request to this page's own site carries the invite (the model description,
  // tokenizer and layer manifests were refused on /p: no cookie there), like the main app
  if (invite && !window.__ndcFetch) {
    const orig = window.fetch.bind(window);
    window.__ndcFetch = true;
    window.fetch = (u, o = {}) => {
      try {
        const url = new URL(typeof u === 'string' ? u : u.url, location.href);
        if (url.origin === location.origin) {
          const h = new Headers(o.headers || (typeof u !== 'string' && u.headers) || {});
          if (!h.has('X-NDC-Token')) h.set('X-NDC-Token', invite);
          return orig(u, { ...o, headers: h });
        }
      } catch (e) {}
      return orig(u, o);
    };
  }
  const page = await import('/shader.js');          // the device code (same as for the Python host)
  const say = (t) => { $('status').textContent = t; };
  // 11-27 (several models): this page asks and helps one model, picked on the page
  let modelPick = 'default';
  try { modelPick = new URLSearchParams(location.search).get('model') || localStorage.getItem('ndc_model') || 'default'; } catch (e) {}
  // a graphics chip for the output layer (a few ms a word instead of ~0.5 s in plain JS)
  const gpuDevice = async () => {
    try {
      const a = navigator.gpu && await navigator.gpu.requestAdapter();
      if (!a) return null;
      return await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize } });
    } catch (e) { return null; }
  };
  const hostKit = async (which = modelPick, { gpu = true } = {}) => {   // 11-27: the output layer on the graphics chip (was plain JS: ~0.5-1 s a word on the 30B)
    say('this device hosts: loading the model’s edges');
    const need = (r) => { if (!r.ok) throw new Error(`${r.url.split('?')[0]}: HTTP ${r.status}`); return r.json(); };
    // another model's files: ?model= on the host's own routes (the Worker sends them to its origin)
    const mfetch = (u, o) => fetch(which && which !== 'default' ? u + (u.includes('?') ? '&' : '?') + 'model=' + encodeURIComponent(which) : u, o);
    const [model, tokData] = await Promise.all([mfetch('/host/model').then(need), mfetch('/host/tokenizer.json').then(need)]);
    const edges = await loadEdges('', mfetch, gpu ? await gpuDevice() : null, { model: model.model_id,
      onProgress: (g, t) => say(`this device hosts: model edges ${Math.round(100 * g / t)}% (from Hugging Face)`) });
    const engine = page.hasWebGPU() ? page.createEngine : page.createCpuEngine;
    return { model, edges, tok: makeTokenizer(tokData), chatPrompt: promptFor(model),
             makeLocal: (a, b) => engine(`/shard?model=${encodeURIComponent(model.shard_model)}&start=${a}&end=${b}`, { onStatus: () => {}, maxSessions: 4 }) };
  };
  // Butch's own machines say so once (?owner=<key>, remembered): they count double when the
  // meeting point picks a host (OWNER_BONUS), so hosting stays with Butch unless clearly beaten
  let owner = new URLSearchParams(location.search).get('owner') || '';
  try { if (owner) localStorage.setItem('ndc_owner', owner); else owner = localStorage.getItem('ndc_owner') || ''; } catch (e) {}
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  // 11-26 (one address): served by the Worker -> its own /meet; served by nodatacentersjustfriends.com
  // (/p, same storage as the site: saved layers, invite, device id carry over) -> the Worker's
  // meeting point, with the invite code this browser saved
  let meetUrl = `${proto}//${location.host}/meet`;
  // served by the Worker (workers.dev or, since 11-27, the main domain): its own /meet
  if (!window.NDC_WORKER && (window.NDC_MEET_URL || !/workers\.dev$|^localhost$|^127\./.test(location.hostname))) {
    let t = new URLSearchParams(location.search).get('token') || '';
    try { t = t || JSON.parse(localStorage.getItem('ndc_token') || '""'); } catch (e) {}
    meetUrl = (window.NDC_MEET_URL || 'wss://ndcjf-meet.ndcjf-meet.workers.dev/meet') + '?token=' + encodeURIComponent(t);
  }
  // 11-27 (crews): the directory sits beside the meeting point
  const crewUrl = meetUrl.replace(/^ws/, 'http').replace(/\/meet(\?|$)/, '/crew$1');
  // 11-27 (docs/PRIVACY.md): a friends-only crew. Everyone with the code helps and asks only
  // inside it; no stranger's device computes these conversations
  let crewCode = '';
  try { crewCode = new URLSearchParams(location.search).get('crew_code') || localStorage.getItem('ndc_private') || ''; } catch (e) {}
  const privateCrew = crewCode ? await privateCrewOf(crewCode) : '';
  if (privateCrew) { try { localStorage.setItem('ndc_private', crewCode); } catch (e) {} }
  // 11-27 (docs/PRIVACY.md): words stay on this device. A computer turns its own questions into
  // numbers and the crew's numbers back into words, with the model's first and last layer
  // (~1.2 GB for the 30B, downloaded once, on the graphics chip when there is one). Phones
  // can't hold that: they send text to the crew's host (the page says so).
  const ua = navigator.userAgent;
  const mobile = /iPhone|iPad|Android|Mobile/i.test(ua) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua));
  // 11-27 (phones keep their words too, opt-in: ~700 MB downloaded once, ~330 MB kept): a
  // 4-bit copy of the output layer finds the likely words, the exact rows pick the winner
  let phoneWords = false;
  try { phoneWords = localStorage.getItem('ndc_phone_words') === '1'; } catch (e) {}
  const phoneKit = async (which) => {
    const mf = (u, o) => fetch(which && which !== 'default' ? u + (u.includes('?') ? '&' : '?') + 'model=' + encodeURIComponent(which) : u, o);
    const model = await (await mf('/host/model')).json();
    const tok = makeTokenizer(await (await mf('/host/tokenizer.json')).json());
    const kit = await savedPhoneKit(model.model_id, { onProgress: (g, t) => say(`keeping your words on this phone: ${Math.round(100 * g / t)}% (once)`) });
    say('');
    return { tok, chatPrompt: promptFor(model), edges: makePhoneEdges(kit) };
  };
  const askKit = mobile ? (phoneWords ? phoneKit : null) : async (which) => {
    say('loading the model’s first and last layer, so your words stay on this device');
    const kit = await hostKit(which, { gpu: true });
    say('');
    return kit;
  };
  window.NDC_WORDS_LOCAL = !mobile;
  if ($('wordsnote')) {
    $('wordsnote').textContent = !mobile
      ? 'On this computer your words stay here: it turns them into numbers and back itself, so the crew\'s host never sees your text.'
      : phoneWords ? 'Your words stay on this phone: it keeps a small copy of the model\'s first and last step (~330 MB).'
      : 'On this phone your question goes to the crew\'s host as text, unless you keep your words here (one download of about 700 MB, then ~330 MB kept):';
    if (mobile) {
      const b = document.createElement('button'); b.type = 'button';
      b.textContent = phoneWords ? 'Stop keeping words on this phone' : 'Keep my words on this phone';
      b.onclick = () => { try { localStorage.setItem('ndc_phone_words', phoneWords ? '0' : '1'); } catch (e) {} location.reload(); };
      $('wordsnote').after(b);
    }
  }
  const c = new Contributor({ meetUrl, crewUrl, model: modelPick, privateCrew, askKit, dev: deviceId(), name: deviceName(),
                              code, owner, ice: ICE, page, hostKit, contribute: false, say,
                              log: (e) => { if (window.NDC_LOG) window.NDC_LOG.push(e); } });
  window.NDC = c;                                   // for tests and support
  window.NDC_LOG = window.NDC_LOG || [];
  const role = () => {
    const r = c.role, h = c.meet && c.meet.host;
    $('role').textContent = (privateCrew ? 'Friends-only crew. ' : '') + (r === 'host' ? 'This device is hosting the crew.'
      : r === 'device' ? `Contributing: carrying work for ${h}.`
      : c.contributing ? 'Contributing: waiting for a host.'
      : h ? 'Connected. Press Contribute to lend this device.' : 'Connected. No host yet: press Contribute.');
    $('contribute').hidden = c.contributing;
  };
  c.onRole = role;
  await c.start();
  role();
  setInterval(role, 2000);
  // 11-26: a browser that pressed Contribute keeps contributing after a reload (new code,
  // a crash, a move from the old site) - nobody has to touch it again
  const q = new URLSearchParams(location.search);
  let was = false;
  // the old site's "contributing" flag counts too (11-27: its pages reload onto this one)
  try { was = localStorage.getItem('ndc_contributing') === '1' || !!JSON.parse(localStorage.getItem('ndc_joined') || 'null'); } catch (e) {}
  if (was || q.get('contribute') === '1') {
    try { localStorage.setItem('ndc_contributing', '1'); } catch (e) {}
    c.contribute();
    role();
  }
  // a timed visit (test moves from the old site): go back when the time is up (at once if past)
  const back = q.get('return'), until = +q.get('until') || 0;
  if (back && until && /^https:\/\//.test(back)) {
    setTimeout(() => { location.href = back; }, Math.max(0, until - Date.now()));
  }
  // 11-27 (checklist "contributor control"): lend all, half or a quarter of this device.
  // Applies when the crew next measures it, so a contributing page reloads to apply it now.
  const lend = $('lend');
  if (lend) {
    try { lend.value = String(+localStorage.getItem('ndc_share') || 1); } catch (e) {}
    lend.onchange = () => {
      try { localStorage.setItem('ndc_share', lend.value); } catch (e) {}
      if (c.contributing) { say('saved: rejoining with the new amount'); setTimeout(() => location.reload(), 600); }
      else say('saved');
    };
  }
  // 11-27 (several models): the picker lists every model with what it needs; picking one
  // rejoins this page with it. "Help where needed": a contributing device whose model nobody
  // has asked for a while moves to a model whose askers are waiting (deploy by demand; an idle
  // model gives its devices back)
  const modelsUrl = crewUrl.replace(/\/crew(\?|$)/, '/models$1');
  const pick = $('model'), needed = $('needed');
  let lastAsked = 0;
  const loadModels = async () => {
    try {
      const j = await (await fetch(modelsUrl, { cache: 'no-store' })).json();
      const list = j.models || [];
      if (pick) {
        pick.replaceChildren(...list.map((m) => {
          const o = document.createElement('option');
          o.value = m.model;
          o.textContent = m.label + (m.ready ? '' : ' (no crew yet)') + (m.needs_devices ? ' · needs devices' : '');
          return o;
        }));
        pick.value = list.some((m) => m.model === modelPick) ? modelPick : 'default';
        pick.parentElement.hidden = list.length < 2;
      }
      return list;
    } catch (e) { return []; }
  };
  const switchModel = (m, why) => {
    try { localStorage.setItem('ndc_model', m); } catch (e) {}
    say(why); setTimeout(() => { const u = new URL(location.href); u.searchParams.delete('model'); location.replace(u); }, 800);
  };
  if (pick) pick.onchange = () => switchModel(pick.value, 'switching model…');
  try { if (needed) needed.checked = localStorage.getItem('ndc_where_needed') !== '0'; } catch (e) {}
  if (needed) needed.onchange = () => { try { localStorage.setItem('ndc_where_needed', needed.checked ? '1' : '0'); } catch (e) {} };
  loadModels();
  let idleSince = Date.now();
  setInterval(async () => {
    const list = await loadModels();
    const mine = list.find((m) => m.model === modelPick);
    if (!mine || mine.askers > 0 || Date.now() - lastAsked < 15 * 60000) { idleSince = Date.now(); return; }
    if (!c.contributing || (needed && !needed.checked) || Date.now() - idleSince < 15 * 60000) return;
    const want = list.filter((m) => m.model !== modelPick && m.needs_devices).sort((a, b) => b.askers - a.askers)[0];
    if (want) switchModel(want.model, `nobody is asking ${mine.label} right now: helping ${want.label}, where people are waiting`);
  }, 60000);
  const pv = $('private');
  if (pv) {
    const show = () => {
      $('pv-on').hidden = !privateCrew; $('pv-off').hidden = !!privateCrew;
      if (privateCrew) {
        $('pv-code').textContent = crewCode;
        const link = new URL(location.href); link.search = ''; link.searchParams.set('crew_code', crewCode);
        $('pv-link').value = link.href;
      }
    };
    const rejoin = (code) => { try { if (code) localStorage.setItem('ndc_private', code); else localStorage.removeItem('ndc_private'); } catch (e) {}
      const u = new URL(location.href); u.searchParams.delete('crew_code'); location.replace(u); };
    $('pv-new').onclick = () => rejoin(newCrewCode());
    $('pv-join').onsubmit = (ev) => { ev.preventDefault(); const v = $('pv-in').value.trim(); if (v.length >= 8) rejoin(v); else say('a crew code is at least 8 characters'); };
    $('pv-leave').onclick = () => rejoin('');
    show();
    if (privateCrew) pv.open = true;
  }
  // the network view sits beside the meeting point (same invite)
  const net = $('netlink');
  if (net) net.href = crewUrl.replace(/\/crew(\?|$)/, '/network$1') + (modelPick !== 'default' ? (crewUrl.includes('?') ? '&' : '?') + 'model=' + encodeURIComponent(modelPick) : '');
  // 11-27 (checklist "contribution statistics"): what this device has helped write, as counted
  // by the hosts it served (not by the device itself)
  const mine = async () => {
    if (!c.contributing || !$('mine')) return;
    try {
      const st = await c.stats();
      if (!st) return;
      $('mine').hidden = false;
      $('mine').textContent = st.words
        ? `This device has helped write ${st.words.toLocaleString()} words for the crew (${st.layer_words.toLocaleString()} layer steps).`
        : 'This device has not helped write any words yet: it counts once the crew answers with its layers.';
    } catch (e) {}
  };
  mine();
  setInterval(mine, 30000);
  $('contribute').onclick = () => {
    try { localStorage.setItem('ndc_contributing', '1'); } catch (e) {}
    c.contribute();
    try { navigator.wakeLock && navigator.wakeLock.request('screen'); } catch (e) {}
    role();
  };
  // 11-27 (Scout in the page): Scout runs whole on this device (a computer with a graphics chip),
  // so its answers never leave it. Loaded the first time a quick question comes up.
  let scoutP = null;
  const scoutOk = !mobile && !!navigator.gpu;
  const getScout = () => {
    if (!scoutP) scoutP = (async () => {
      const info = await (await fetch('/scout/local/info', { cache: 'no-store' })).json();
      if (!info.available) throw new Error(info.why || 'no Scout here');
      say('loading Scout on this device (once)…');
      const sc = await page.startLocalScout({ info, say: () => {} });
      say('');
      return sc;
    })().catch((e) => { scoutP = null; throw e; });
    return scoutP;
  };
  $('ask').onsubmit = async (ev) => {
    ev.preventDefault();
    const q = $('q').value.trim();
    if (!q) return;
    lastAsked = Date.now();
    // 11-27 (checklist "notifications"): a tab in the background says when its answer is done
    try { if (window.Notification && Notification.permission === 'default') Notification.requestPermission(); } catch (e) {}
    $('q').value = '';
    const out = document.createElement('div');
    out.className = 'turn';
    out.innerHTML = '<p class="you"></p><p class="crew">…</p>';
    out.querySelector('.you').textContent = q;
    $('log').prepend(out);
    const crew = out.querySelector('.crew');
    const [route, why] = scoutRoute(q);
    if (route === 'scout' && scoutOk) {
      try {
        const sc = await getScout();
        let all = '';
        await sc.generate([{ role: 'user', content: q }], 900, (w) => { all += w; crew.textContent = all.replace(/<think>[\s\S]*?(<\/think>|$)/, '').trim() || '…'; });
        crew.textContent = all.replace(/<think>[\s\S]*?<\/think>/, '').trim();
        const tag = document.createElement('p'); tag.className = 'small';
        tag.textContent = `Scout answered on this device (${why}). Say "ask the crew" for the big model.`;
        out.append(tag);
        return;
      } catch (e) { /* no Scout here: the crew answers */ }
    }
    try {
      const text = await c.chat([{ role: 'user', content: q }], {
        maxTokens: 600,
        onText: (w, all) => { crew.textContent = all.replace(/<think>[\s\S]*?(<\/think>|$)/, '').trim() || '…'; },
        onRestart: () => { crew.textContent = '… (asking again)'; },
        onQueued: (n) => { crew.textContent = `… (the crew is busy: you are number ${n} in line)`; },
      });
      crew.textContent = text.replace(/<think>[\s\S]*?<\/think>/, '').trim();
      try {
        if (document.hidden && window.Notification && Notification.permission === 'granted') {
          const n = new Notification('The crew answered', { body: q.slice(0, 100), icon: '/static/fox/icon-180.png' });
          n.onclick = () => { window.focus(); n.close(); };
        }
      } catch (e) {}
    } catch (e) {
      crew.textContent = 'No answer: ' + e.message;
      crew.classList.add('bad');
    }
  };
  return c;
}
