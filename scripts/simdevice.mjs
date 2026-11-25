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
//   corrupt     its forward replies come back as garbage (a device whose math is wrong)
//   mem_layers  the "page" is killed while loading more layers than this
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
let loads = 0, leaving = false, current = null;

function startPage(why) {
  if (leaving) return;
  log('page opens' + (why ? ` (${why})` : ''));
  const w = new Worker(new URL('./simpage.mjs', import.meta.url),
                       { workerData: { host, profile, loads } });
  current = w;
  w.on('message', (m) => {
    if (m.type === 'log') { if (process.env.SIM_VERBOSE) log(m.text); return; }
    if (m.type === 'oom') {
      log(`out of memory loading layer ${m.layers} (limit ${profile.mem_layers}): page killed`);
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
      w.terminate().then(() => startPage('reload'));
    }
  });
  w.on('error', (e) => { log('page error: ' + e.message); });
}

function kill(why) {
  const w = current;
  current = null;
  w.terminate().then(() => setTimeout(() => startPage('after ' + why), profile.reload_ms ?? 1500));
}

process.on('SIGTERM', () => { leaving = true; process.exit(0); });
startPage();
