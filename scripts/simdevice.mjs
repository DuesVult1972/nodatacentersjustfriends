// Simulated device for testing the host without phones.
//
//   node scripts/simdevice.mjs <host-url> '<profile json>'
//
// Runs the REAL worker page code (startWorkerPage from /shader.js, CPU engine)
// inside a worker thread. Killing the thread is what the browser does to a page
// that runs out of memory: no cleanup runs, so the page's crash marker survives
// (localStorage is a file here) and the next "page" reports it, exactly like a
// phone. Saved slices persist in a folder, like the Cache API.
//
// Profile fields (all optional):
//   name        name the page asks for ("device" -> derived from ua)
//   ua          user agent (default an iPhone)
//   dir         state folder (default /tmp/qm-sim/<name>)
//   probe       fields that replace the speed check's answer, e.g.
//               {"ms_per_layer": 14, "kind": "ios"}
//   slow_ms     extra ms per layer per forward (a slow device)
//   slow_load_s a load takes this long (progress frames meanwhile)
//   corrupt     its forward (and helper check) replies come back as garbage
//   corrupt_seed  layer pieces it hands to other devices (seeding) are garbage
//   mem_layers  the "page" is killed while loading more layers than this, and its
//               memory test (spike) is killed past the same size
//   spike_blind the memory test passes but loads still die (learned from crashes)
//
// WebRTC (seeding) needs `npm install` in scripts/ (node-datachannel). It runs in
// this main thread: the library crashes inside worker threads.
//   drop_load   close the connection (a network drop) during the Nth load (1-based)
//   freeze_load freeze the page (socket stays open) during the Nth load
//   leave_after seconds after the first successful load: leave for good
//   deaf_after  seconds after the first load: the connection silently stops
//               delivering frames to the page (half-open, no error anywhere)
//   reload_ms   how long a killed page takes to come back (default 1500)
import { Worker } from 'node:worker_threads';
import { mkdirSync } from 'node:fs';

const [host, profileText] = process.argv.slice(2);
const profile = JSON.parse(profileText || '{}');
profile.ua = profile.ua || 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Safari/604.1';
profile.dir = profile.dir || `/tmp/qm-sim/${profile.name || 'device'}`;
mkdirSync(profile.dir, { recursive: true });

const log = (msg) => console.log(`[sim ${profile.name || '?'}] ${msg}`);

// The page's WebRTC runs here (node-datachannel crashes inside worker threads);
// simpage.mjs forwards its RTCPeerConnection calls and gets the events back.
let RTC = null;
try { RTC = (await import('node-datachannel/polyfill')).RTCPeerConnection; } catch (e) { log('no WebRTC: ' + e.message); }
const rtcPcs = new Map(), rtcDcs = new Map();
const gatheredPc = (pc) => new Promise((r) => {
  if (pc.iceGatheringState === 'complete') return r();
  const t = setTimeout(r, 3000);
  pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState === 'complete') { clearTimeout(t); r(); } });
});
function wireDc(w, id, dc) {
  dc.binaryType = 'arraybuffer';
  rtcDcs.set(id, dc);
  const to = (m) => { try { w.postMessage({ type: 'rtc-r', dc: id, ...m }); } catch (e) {} };
  // a browser's bufferedAmount is live; keep the page's copy current (the page's
  // backpressure loop waits on it)
  let last = 0;
  const tick = setInterval(() => { let a = 0; try { a = dc.bufferedAmount; } catch (e) {} if (a !== last) { last = a; to({ ev: 'buffered', amount: a }); } }, 20);
  dc.onopen = () => to({ ev: 'open' });
  dc.onclose = () => { clearInterval(tick); to({ ev: 'close' }); };
  dc.onmessage = (ev) => to({ ev: 'message', data: ev.data });
}
async function rtcHost(w, m) {
  const reply = (result, error) => { try { w.postMessage({ type: 'rtc-r', rid: m.rid, result, error }); } catch (e) {} };
  try {
    if (m.op === 'new') {
      const pc = new RTC({ iceServers: (m.cfg.iceServers || []) });
      pc.ondatachannel = (ev) => { const id = `in-${process.pid}-${Math.random().toString(36).slice(2)}`; wireDc(w, id, ev.channel);
                                   try { w.postMessage({ type: 'rtc-r', ev: 'datachannel', pc: m.pc, dc: id, label: ev.channel.label }); } catch (e) {} };
      rtcPcs.set(m.pc, pc); return;
    }
    const pc = rtcPcs.get(m.pc);
    if (m.op === 'dc') { wireDc(w, m.dc, pc.createDataChannel(m.label, m.opts)); return; }
    if (m.op === 'offer' || m.op === 'answer') {
      await pc.setLocalDescription(m.op === 'offer' ? await pc.createOffer() : await pc.createAnswer());
      await gatheredPc(pc); reply(pc.localDescription.sdp); return;
    }
    if (m.op === 'remote') { await pc.setRemoteDescription(m.desc); reply(true); return; }
    if (m.op === 'send') {
      const dc = rtcDcs.get(m.dc); if (!dc || dc.readyState !== 'open') return;
      dc.send(typeof m.data === 'string' ? m.data : new Uint8Array(m.data));
      try { w.postMessage({ type: 'rtc-r', dc: m.dc, ev: 'buffered', amount: dc.bufferedAmount }); } catch (e) {}
      return;
    }
    if (m.op === 'dcclose') { const dc = rtcDcs.get(m.dc); if (dc) dc.close(); return; }
    if (m.op === 'close') { if (pc) pc.close(); rtcPcs.delete(m.pc); return; }
  } catch (e) { if (m.rid) reply(null, String(e.message || e)); }
}
function rtcCloseAll() {
  for (const pc of rtcPcs.values()) { try { pc.close(); } catch (e) {} }
  rtcPcs.clear(); rtcDcs.clear();
}
let loads = 0, leaving = false, current = null;

function startPage(why) {
  if (leaving) return;
  log('page opens' + (why ? ` (${why})` : ''));
  const w = new Worker(new URL('./simpage.mjs', import.meta.url),
                       { workerData: { host, profile, loads } });
  current = w;
  w.on('message', (m) => {
    if (m.type === 'rtc') { if (RTC) rtcHost(w, m); return; }
    if (m.type === 'log') { if (process.env.SIM_VERBOSE) log(m.text); return; }
    if (m.type === 'oom') {
      log(m.spike_mb ? `out of memory in the memory test at ${m.spike_mb} MB: page killed (no layers loaded)`
                     : `out of memory loading layer ${m.layers} (limit ${profile.mem_layers}): page killed`);
      kill('killed (out of memory)');
      return;
    }
    if (m.type === 'load-start') {
      loads += 1;
      log(`load #${loads}: ${m.layers} layer(s)`);
      if (profile.mem_layers !== undefined && m.layers > profile.mem_layers) {
        // the page itself reports the layer that doesn't fit ('oom' below); this is
        // only a fallback for a load that never reports per-layer progress
        const me = w;
        setTimeout(() => { if (current === me) { log(`out of memory at ${m.layers} layers (limit ${profile.mem_layers}, no per-layer report): page killed`); kill('killed (out of memory)'); } }, 5000);
      } else if (profile.drop_load === loads) {
        log('network drop during load');
        w.postMessage({ type: 'drop' });
      } else if (profile.freeze_load === loads) {
        log('page freezes during load (socket stays open)');
        w.postMessage({ type: 'freeze' });
      }
    }
    if (m.type === 'loaded' && profile.deaf_after !== undefined && !profile._deafDone) {
      profile._deafDone = true;
      setTimeout(() => { log('connection goes silent (half-open)'); w.postMessage({ type: 'deaf' }); },
                 profile.deaf_after * 1000);
    }
    if (m.type === 'loaded' && profile.leave_after !== undefined && !leaving) {
      setTimeout(() => { log('leaves for good'); leaving = true; w.terminate().then(() => process.exit(0)); },
                 profile.leave_after * 1000);
    }
    if (m.type === 'reload') {
      rtcCloseAll();
      w.terminate().then(() => startPage('reload'));
    }
  });
  w.on('error', (e) => { log('page error: ' + e.message); });
}

function kill(why) {
  const w = current;
  current = null;
  rtcCloseAll();                         // a killed page's connections die with it
  w.terminate().then(() => setTimeout(() => startPage('after ' + why), profile.reload_ms ?? 1500));
}

process.on('SIGTERM', () => { leaving = true; process.exit(0); });
startPage();
