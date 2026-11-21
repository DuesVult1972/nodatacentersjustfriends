// Join over the REAL internet path: headless phone-sized Chrome opens the public
// invite link (through Cloudflare), runs the device check, joins, then asks the
// crew one real question from inside the page (the invite cookie rides along).
//   node remote_join.mjs <out_dir> <invite_url>
import { launch, sleep } from './cdp.mjs';
import fs from 'fs';
const [DIR, LINK] = process.argv.slice(2);
const SH = DIR + '/shots'; fs.mkdirSync(SH, { recursive: true });
const txt = (sel) => `((document.querySelector(${JSON.stringify(sel)})||{}).textContent||'')`;
const stepCls = (k) => `((document.querySelector('#steps li[data-k=${k}]')||{}).className||'')`;
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const dev = await launch({ dir: DIR });
try {
  await dev.mobile(true);
  await dev.nav(LINK); await sleep(1500);
  log('opened:', await dev.ev(txt('#wl-h1')));
  await dev.tap('#joinbtn');
  let last = '';
  for (let i = 0; i < 900; i++) {
    const now = (await dev.ev(`[...document.querySelectorAll('#steps li')].map(l=>l.dataset.k+':'+l.className).join(' ')`)) + ' | ' + (await dev.ev(txt('#steps li[data-k=load]')));
    if (now !== last) { log(now); last = now; }
    if ((await dev.ev(stepCls('online'))) === 'done') break;
    if (i % 60 === 0) await dev.shot(`${SH}/join_${i}.png`);
    await sleep(1000);
  }
  await dev.shot(SH + '/join_final.png');
  log('ONLINE?', (await dev.ev(stepCls('online'))) === 'done', '|', await dev.ev(txt('#wl-h1')));
  let st;
  for (let i = 0; i < 120; i++) { st = await dev.ev(`fetch('/friends/status').then(r=>r.json())`, true); if (st.crew?.available && st.me?.eligible) break; await sleep(1000); }
  log('status:', JSON.stringify({ crew: st.crew, me: st.me, counts: st.counts }).slice(0, 400));
  const job = await dev.ev(`fetch('/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:'heavy',messages:[{role:'user',content:'In two sentences, why can friends sharing their devices replace a data center for small AI models?'}],max_tokens:120})}).then(r=>r.json())`, true);
  log('job:', JSON.stringify(job).slice(0, 300));
  const id = job.id || job.job_id;
  const t0 = Date.now();
  for (let i = 0; i < 600 && id; i++) {
    const j = await dev.ev(`fetch('/jobs/${id}').then(r=>r.json())`, true);
    if (['done', 'error', 'failed', 'cancelled'].includes(j.status)) { log('ANSWER', j.status, ((Date.now() - t0) / 1000).toFixed(0) + 's:', JSON.stringify(j).slice(0, 900)); break; }
    await sleep(1000);
  }
} finally { await dev.close(); }
