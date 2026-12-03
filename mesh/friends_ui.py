"""No Data Centers, Just Friends -- the app page (V3, 2026-11-21).

One page, several screens (hash routes):

    #welcome      first visit: Scout checks this device and loads its layers (the
                  real engine, keyed off its real status lines); the host Mac sees
                  "this Mac runs the camp" instead
    #home         "let me gather some information about what you want to do today"
    #chats        every chat, grouped under projects (stored on this device only)
    #chat/<id>    one chat: Scout answers quick things; crew-sized requests go
                  through the prompt-builder (clarifying questions -> a brief the
                  user can edit -> the crew queue, with every step explained)
    #map  #gear   camps, devices, settings

Scout is a fox in the corner with word bubbles. Model text is always set with
textContent, never innerHTML. Pose art is placeholder until the redraw.
"""

CSS = r"""
:root, [data-theme="frontier"] {
  --cream: #fff1d4; --paper: #fff8e8; --orange: #f47a27; --green: #2d7b4c; --mustard: #f6c84a;
  --sky: #63b9e7; --coral: #f58e89; --ink: #202020; --muted: #5d5346; --white: #fff;
  --bg: var(--cream); --card: var(--paper); --accent: var(--orange); --accent-ink: var(--ink);
  --ok: var(--green); --bad: #c0392b; --bw: 3px; --r: 18px; --pop: 4px 4px 0 var(--ink);
  --display: "Rockwell", "Rockwell Nova", "Roboto Slab", "American Typewriter", Georgia, serif;
  --sans: -apple-system, "Segoe UI", system-ui, sans-serif;
}
[data-theme="mono"] {
  --cream: #fff; --paper: #fff; --orange: #111; --green: #111; --mustard: #e9e9e9; --sky: #f2f2f2;
  --coral: #ddd; --ink: #0a0a0a; --muted: #666; --bg: #fff; --card: #fff; --accent: #0a0a0a;
  --accent-ink: #fff; --ok: #1d7a4f; --bad: #b42318; --bw: 1.5px; --r: 12px; --pop: none;
  --display: -apple-system, "Helvetica Neue", system-ui, sans-serif;
}
[data-theme="mono"] .fox { filter: grayscale(1) contrast(1.1); }
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.5 var(--sans); }
html { overflow-x: hidden; }   /* not on body: that breaks the sticky header */
body { min-height: 100vh; background-image: radial-gradient(rgba(120, 80, 20, .06) 1px, transparent 1px); background-size: 6px 6px; }
[data-theme="mono"] body { background-image: none; }
/* background choices (Gear): only the page + card colours change */
html[data-theme="frontier"][data-bg="sage"]  { --cream: #e4efdc; --paper: #f5f9f0; --muted: #4c5a46; }
html[data-theme="frontier"][data-bg="mint"]  { --cream: #dcf2e8; --paper: #f2fbf6; --muted: #445a50; }
html[data-theme="frontier"][data-bg="sky"]   { --cream: #e0eef7; --paper: #f4f9fd; --muted: #46525c; }
html[data-theme="frontier"][data-bg="fog"]   { --cream: #ebede7; --paper: #f8f9f5; --muted: #50544b; }
html[data-theme="frontier"][data-bg="sage"] body, html[data-theme="frontier"][data-bg="mint"] body,
html[data-theme="frontier"][data-bg="sky"] body, html[data-theme="frontier"][data-bg="fog"] body {
  background-image: radial-gradient(rgba(30, 60, 40, .06) 1px, transparent 1px); }
#gear-rewards .chip:not(.picked) { opacity: .42; filter: grayscale(1); }
.lb { margin-top: 6px; display: grid; gap: 4px; }
.lbrow { display: grid; grid-template-columns: 2.2em 1fr auto; gap: 8px; padding: 4px 8px; border-radius: 8px; }
.lbrow.you { background: rgba(240, 120, 40, .14); font-weight: 700; }
/* 11-29 (Butch): pick the crew's model; bigger ones unlock as friends join */
.modelbtn { display: block; width: 100%; text-align: left; margin: 10px 0 2px; padding: 10px 14px; border: 2px dashed var(--ink); border-radius: var(--r); background: var(--card); cursor: pointer; font: inherit; }
.modelbtn span { color: var(--muted); font-size: 14px; }
#models-back { position: fixed; inset: 0; background: rgba(0,0,0,.35); z-index: 30; }
#models-back[hidden], #models-pop[hidden] { display: none; }
/* 12-01 (Butch: "deep brief should be default but a toggle for normal prompt interaction, with a popup
   that it's slower and why"): the switch beside Send, and its popup */
/* 12-01 (Butch: "not really clear deep brief is a toggle, make it look like a slider"): a real switch */
.mode-btn { flex: none; align-self: center; display: flex; flex-direction: column; align-items: center; gap: 3px;
  background: none; border: 0; padding: 2px; cursor: pointer; font: 800 10px/1 var(--sans); color: var(--ink); white-space: nowrap; }
.mode-btn .trk { position: relative; width: 38px; height: 22px; border: 2px solid var(--ink); border-radius: 999px;
  background: var(--white); box-shadow: 2px 2px 0 var(--ink); transition: background .15s; }
.mode-btn .trk i { position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%;
  background: var(--ink); transition: transform .15s; }
.mode-btn[aria-checked="true"] .trk { background: var(--mustard); }
.mode-btn[aria-checked="true"] .trk i { transform: translateX(16px); }
/* 12-01 (Butch: "effort as a sub setting of the deep brief toggle, in the chat"): a small ▾ beside the switch opens it */
.deep-grp { flex: none; align-self: center; display: flex; align-items: flex-start; gap: 1px; }
.deep-more { border: 0; background: none; font: 800 16px/1 var(--sans); color: var(--ink); padding: 6px 6px; min-width: 28px; min-height: 32px; cursor: pointer; }
.deep-more[hidden] { display: none; }
.deep-more[aria-expanded="true"] { transform: rotate(180deg); }
#deep-menu { position: fixed; z-index: 32; width: 230px; background: var(--white); border: var(--bw, 2px) solid var(--ink); border-radius: 14px;
  box-shadow: 3px 3px 0 var(--ink); padding: 10px 12px; font-size: 14px; }
#deep-menu[hidden] { display: none; }
#deep-menu .row { display: flex; gap: 8px; margin: 8px 0 6px; }
#deep-menu .hint { font-size: 12px; opacity: .75; }
.mode-btn:focus-visible .trk { outline: 3px solid var(--ink); outline-offset: 2px; }
#mode-back { position: fixed; inset: 0; background: rgba(0,0,0,.35); z-index: 30; }
#mode-back[hidden], #mode-pop[hidden] { display: none; }
#mode-pop { position: fixed; z-index: 31; left: 50%; top: 18vh; transform: translateX(-50%); width: min(460px, 92vw);
  background: var(--card); border: var(--bw) solid var(--ink); border-radius: var(--r); box-shadow: var(--pop); padding: 16px 18px; }
#mode-pop h3 { font-family: var(--display); margin: 0 0 8px; font-size: 20px; }
#mode-pop p { margin: 0 0 10px; font-size: 15px; }
#models-pop { position: fixed; z-index: 31; left: 50%; top: 6vh; transform: translateX(-50%); width: min(560px, 94vw); max-height: 86vh; overflow: auto;
  background: var(--card); border: var(--bw) solid var(--ink); border-radius: var(--r); box-shadow: var(--pop); padding: 16px 18px; }
#models-pop h3 { font-family: var(--display); margin: 0 0 4px; font-size: 22px; }
#models-pop .x { position: absolute; top: 8px; right: 10px; background: none; border: 0; font-size: 24px; cursor: pointer; }
.mrow { border: 2px solid var(--ink); border-radius: 12px; padding: 10px 12px; margin-top: 10px; background: var(--white); }
.mrow.locked { opacity: .62; background: var(--paper); }
.mrow.locked:hover, .mrow.locked.open { opacity: 1; }
.mrow .top { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; cursor: pointer; }
.mrow .top b { font-size: 16px; }
.mrow .tag { font-size: 12px; }
.mrow .more { display: none; margin-top: 8px; font-size: 14px; line-height: 1.45; }
.mrow:hover .more, .mrow.open .more { display: block; }
.mbar { height: 8px; border: 2px solid var(--ink); border-radius: 99px; overflow: hidden; margin: 6px 0; background: var(--white); }
.mbar i { display: block; height: 100%; background: var(--orange); }
/* 11-29 (Butch): the big word on the homepage */
.decen { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; text-decoration: none; color: var(--ink); margin: 14px 0 2px; }
.decen b { font-family: var(--display); font-weight: 900; font-size: 30px; letter-spacing: 2px; color: var(--orange); }
.decen span { font-size: 14px; color: var(--muted); }
@media (max-width: 520px) { .decen b { font-size: 24px; } }
/* "why" next to the name, and its bubble. 11-28 (Butch): it sits under "Centers,", beside "Just Friends" */
.brand { display: flex; flex-direction: column; align-items: flex-start; flex: none; }
.brand .mark { padding: 0 4px; }
.brand2 { display: flex; align-items: center; gap: 6px; }
.brand .why-btn { padding: 2px 7px; font-size: 11px; box-shadow: 1px 1px 0 var(--ink); }
.why-btn { font: 800 12px/1 var(--sans); border: 2px solid var(--ink); background: var(--white); border-radius: 999px;
  padding: 5px 9px; cursor: pointer; box-shadow: 2px 2px 0 var(--ink); }
#why-pop { position: fixed; z-index: 12; left: 12px; right: 12px; max-width: 460px; background: var(--card);
  border: var(--bw) solid var(--ink); border-radius: var(--r); box-shadow: var(--pop); padding: 16px 18px 14px; }
#why-pop[hidden] { display: none; }
#why-pop h3 { font-family: var(--display); margin: 0 0 8px; font-size: 20px; }
#why-pop ul { margin: 0; padding-left: 20px; } #why-pop li { margin: 6px 0; }
#why-pop .x { position: absolute; top: 8px; right: 10px; background: none; border: 0; font-size: 22px; cursor: pointer; }
#why-pop::before { content: ""; position: absolute; top: -14px; left: 70px; border: 12px solid transparent; border-top: 0;
  border-bottom: 14px solid var(--ink); }
button, a.btn, select, input, textarea { font: inherit; color: inherit; }
button, a.btn { cursor: pointer; }
:focus-visible { outline: 3px solid var(--sky); outline-offset: 2px; }
h1, h2, h3, .display { font-family: var(--display); font-weight: 800; letter-spacing: -.01em; }
.wrap { max-width: 800px; margin: 0 auto; padding: 0 16px; }
.demo { background: var(--mustard); color: var(--ink); text-align: center; font: 700 12px var(--sans);
  letter-spacing: .06em; padding: 4px; border-bottom: var(--bw) solid var(--ink); }
header.top { position: sticky; top: 0; z-index: 6; background: var(--bg); border-bottom: var(--bw) solid var(--ink); }
header.top .wrap { display: flex; align-items: center; gap: 10px; height: 60px; max-width: 1040px; }
header.top .btn, header.top .mark, nav.tabs button { white-space: nowrap; }
@media (min-width: 641px) and (max-width: 900px) { .pulse { display: none; } }
.mark { font-family: var(--display); font-weight: 900; font-size: 18px; line-height: 1.05; background: none; border: 0; padding: 4px; text-align: left; }
.mark b { color: var(--orange); }
.spacer { flex: 1; }
.pulse { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 700;
  border: var(--bw) solid var(--ink); border-radius: 99px; padding: 4px 10px; background: var(--card); white-space: nowrap; }
.pulse i { width: 9px; height: 9px; border-radius: 50%; background: #999; position: relative; }
.pulse i.on { background: var(--green); }
.pulse i.on::after { content: ""; position: absolute; inset: -4px; border-radius: 50%;
  border: 2px solid var(--green); animation: ping 1.8s ease-out infinite; }
@keyframes ping { from { transform: scale(.6); opacity: 1; } to { transform: scale(1.8); opacity: 0; } }
nav.tabs { display: flex; gap: 6px; }
nav.tabs button { border: var(--bw) solid var(--ink); background: var(--card); border-radius: 12px;
  padding: 6px 12px; font-weight: 800; font-family: var(--display); box-shadow: var(--pop); transition: transform .08s; }
nav.tabs button[aria-selected="true"] { background: var(--mustard); }
nav.tabs button:active, .btn:active { transform: translate(3px, 3px); box-shadow: none; }
.btn { border: var(--bw) solid var(--ink); background: var(--accent); color: var(--accent-ink);
  border-radius: 14px; padding: 10px 18px; font-weight: 800; font-family: var(--display);
  box-shadow: var(--pop); text-decoration: none; display: inline-block; transition: transform .08s; }
.btn.alt { background: var(--card); color: var(--ink); }
.btn.green { background: var(--green); color: #fff; }
.btn.small { padding: 5px 12px; font-size: 14px; border-radius: 11px; }
.btn:disabled { opacity: .5; cursor: default; }
.link { background: none; border: 0; padding: 6px 2px; text-decoration: underline; color: var(--muted); font-weight: 700; cursor: pointer; }
.card { background: var(--card); border: var(--bw) solid var(--ink); border-radius: var(--r); box-shadow: var(--pop); padding: 14px 16px; }
.note { font-size: 13px; color: var(--muted); }
.row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.view[hidden] { display: none !important; }
.menu-btn { background: none; border: 0; padding: 8px 6px; margin-right: 6px; cursor: pointer; display: inline-flex; flex-direction: column; gap: 4px; }
.menu-btn i { display: block; width: 22px; height: 3px; border-radius: 2px; background: var(--ink); }
#drawer { position: fixed; top: 0; left: 0; bottom: 0; width: min(320px, 86vw); z-index: 30; background: var(--bg);
  border-right: var(--bw) solid var(--ink); padding: 14px 12px calc(14px + env(safe-area-inset-bottom)); overflow-y: auto;
  transform: translateX(-105%); transition: transform .2s ease-out; box-shadow: var(--pop); }
body.drawer-open #drawer { transform: none; }
#drawer-back { position: fixed; inset: 0; z-index: 29; background: rgba(0,0,0,.25); opacity: 0; transition: opacity .2s; }
body.drawer-open #drawer-back { opacity: 1; }
#drawer .dhead { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; font-size: 18px; }
#drawer .x { background: none; border: 0; font-size: 26px; cursor: pointer; line-height: 1; }
#drawer .row { gap: 8px; margin-bottom: 8px; }
#drawer .dsec { font-size: 13px; font-weight: 800; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 14px 4px 6px; }
#drawer .ditem { display: flex; justify-content: space-between; gap: 8px; width: 100%; text-align: left; background: none; border: 0;
  border-radius: 10px; padding: 9px 10px; font: inherit; color: inherit; cursor: pointer; overflow: hidden; }
#drawer .ditem:hover, #drawer .ditem.on { background: rgba(0,0,0,.07); }
#drawer .ditem.proj { font-weight: 700; }
#drawer .ditem.sub { padding-left: 26px; font-size: 14px; }
#drawer .ditem .when { font-size: 12px; color: var(--muted); flex: none; }
/* the chat box belongs to Home and the chat; elsewhere it only covered the bottom of the list */
body[data-view="chats"] footer.composer, body[data-view="map"] footer.composer,
body[data-view="gear"] footer.composer, body[data-view="welcome"] footer.composer { display: none; }
.view { padding-bottom: 40px; }
.view.enter { animation: enter .26s ease-out; }
@keyframes enter { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@media (max-width: 640px) {
  nav.tabs { position: fixed; left: 0; right: 0; bottom: 0; z-index: 7; background: var(--bg);
    border-top: var(--bw) solid var(--ink); padding: 8px 10px calc(8px + env(safe-area-inset-bottom)); justify-content: space-around; }
  nav.tabs button { flex: 1; padding: 6px 4px; }
  .mark { font-size: 15px; }
  footer.composer { bottom: 62px !important; }
  .view { padding-bottom: 90px; }
  main#v-chat.wrap, body[data-view="chat"] footer.composer .wrap { padding: 0 6px; }
  .msg.bot { gap: 6px; }
  .av, .av .fox { width: 30px; }
  .msg.bot .say { padding-left: 12px; padding-right: 12px; }
  .msg.user { max-width: 92%; }
  body[data-view="home"] .view, body[data-view="chat"] .view { padding-bottom: 220px; }   /* clear of chat box + tabs */
  #clippy { bottom: 178px !important; right: 6px; }
  #clippy:not(.talking) { display: none !important; }   /* phones: Scout pops up only to say something */
  #thread { padding-bottom: 280px; }
  .item { flex-wrap: wrap; } .item .open { flex-basis: 100%; } .item .acts { width: 100%; justify-content: flex-start; }
  .pulse .long { display: none; }
  .mark { font-size: 14px; }
  header.top .wrap { gap: 8px; }
  #clippy.low { bottom: 76px !important; }
}
/* ---- the fox (placeholder art; gentle motion until the redraw) ------------ */
.fox { display: block; user-select: none; -webkit-user-drag: none; transform-origin: 50% 100%; }
.anim-idle { animation: idle 3.2s ease-in-out infinite; }
.anim-pop { animation: pop .35s ease-out; }
.anim-think { animation: think 2.4s ease-in-out infinite; }
@keyframes idle { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-3px); } }
@keyframes think { 0%, 100% { transform: rotate(0); } 50% { transform: rotate(-3deg); } }
@keyframes pop { from { transform: scale(.85); opacity: 0; } to { transform: scale(1); opacity: 1; } }
body.typing .fox { animation-play-state: paused !important; }
html.calm *, html.calm *::before, html.calm *::after { animation: none !important; transition: none !important; }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
/* ---- word bubbles ------------------------------------------------------- */
.say { position: relative; background: var(--card); border: var(--bw) solid var(--ink); border-radius: 20px;
  padding: 12px 16px; box-shadow: var(--pop); }
.say::before { content: ""; position: absolute; left: -13px; top: 18px; width: 18px; height: 18px; background: var(--card);
  border-left: var(--bw) solid var(--ink); border-bottom: var(--bw) solid var(--ink); transform: rotate(45deg); }
.say.big h1 { font-size: 27px; line-height: 1.15; margin: 0 0 6px; }
.say.big p { margin: 0; color: var(--muted); }
.hero { display: flex; align-items: center; gap: 18px; padding: 26px 0 10px; }
.hero .fox { width: 150px; flex: none; }
@media (max-width: 520px) { .hero { gap: 12px; } .hero .fox { width: 104px; } .say.big h1 { font-size: 21px; } }
/* ---- home + chats -------------------------------------------------------- */
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }
.chip { border: var(--bw) solid var(--ink); background: var(--white); border-radius: 99px; padding: 6px 14px;
  font-weight: 700; font-size: 14px; cursor: pointer; transition: transform .08s, background .15s; min-height: 36px; }
.chip:hover { background: var(--mustard); }
.chip[aria-pressed="true"] { background: var(--mustard); }   /* 12-01: the picked one shows (effort, background) */
.chip:active { transform: translate(2px, 2px); }
.chip.picked { background: var(--mustard); }
.chip:disabled { opacity: .55; cursor: default; }
.chip:disabled.picked { opacity: 1; }
#crewcard { margin: 6px 0 4px; padding: 10px 14px; border: var(--bw) solid var(--ink); border-radius: 14px; background: var(--card); }
#crewcard.ok { border-color: var(--ok); } #crewcard b { margin-right: 6px; } #crewcard .note { display: inline; }
#crewcard .bar { height: 10px; border: 2px solid var(--ink); border-radius: 999px; overflow: hidden; margin: 8px 0 4px; background: var(--white); }
#crewcard .bar i { display: block; height: 100%; background: var(--accent); transition: width .6s ease; }
h2.sec { font-size: 20px; margin: 22px 0 8px; display: flex; align-items: center; gap: 8px; }
.list { display: flex; flex-direction: column; gap: 8px; }
.item { display: flex; align-items: center; gap: 10px; background: var(--card); border: var(--bw) solid var(--ink);
  border-radius: 14px; padding: 8px 12px; }
.item .open { flex: 1; min-width: 0; background: none; border: 0; text-align: left; padding: 6px 0; cursor: pointer; }
.item .open b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.item .open .note { display: block; }
.item .acts { display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }
.item.swipe { position: relative; overflow: hidden; padding: 0; display: block; }
.item.swipe .face { position: relative; z-index: 1; display: flex; align-items: center; gap: 6px; background: var(--card);
  padding: 8px 4px 8px 12px; transition: transform .22s ease; touch-action: pan-y; }
.item.swipe .tray { position: absolute; top: 0; right: 0; bottom: 0; display: flex; }
.item.swipe .tray button { border: 0; border-left: 2px solid var(--ink); padding: 0 14px; font-weight: 700; cursor: pointer; min-width: 70px; }
.tray .t-move { background: var(--sky); color: var(--ink); }
.tray .t-ren { background: var(--mustard); color: var(--ink); }
.tray .t-del { background: var(--bad); color: #fff; }
.item .more { background: none; border: 0; font-size: 22px; line-height: 1; padding: 6px 10px; cursor: pointer; color: var(--muted); border-radius: 10px; }
.item .more:hover, .item .more:focus-visible { background: rgba(32,32,32,.08); }
.item.swipe .open { flex-basis: auto; }
.hero.quoting .say.big h1 { font-size: 19px; line-height: 1.3; font-style: italic; }
.hero.quoting .say.big p { font-weight: 700; }
.stop-btn { flex: none; width: 46px; height: 46px; align-self: center; border-radius: 50%; border: var(--bw) solid var(--ink);
  background: var(--white); display: grid; place-items: center; cursor: pointer; padding: 0; box-shadow: 2px 2px 0 var(--ink); }
.stop-btn i { width: 14px; height: 14px; background: var(--ink); border-radius: 2px; display: block; }
.stop-btn[hidden] { display: none; }
.stop-btn:focus-visible { outline: 3px solid var(--sky); outline-offset: 2px; }
.exportbar { gap: 14px; margin-top: 6px; font-size: 14px; }
.memlist { margin: 4px 0 10px; } .memlist .note { margin: 2px 0 6px; }
.memrow { display: flex; gap: 8px; align-items: baseline; padding: 6px 0; border-top: 1px dashed rgba(32,32,32,.25); }
.memrow span { flex: 1; } .memrow .link { flex: none; }
.movebox { padding: 4px 0; width: 100%; } .movebox .chips { margin: 8px 0 0; }
#undo { position: fixed; left: 50%; transform: translateX(-50%); z-index: 9; display: flex; gap: 16px; align-items: center;
  background: var(--ink); color: #fff; border-radius: 999px; padding: 6px 8px 6px 18px; box-shadow: var(--pop);
  white-space: nowrap; font-weight: 600; animation: undoIn .18s ease-out; }
@keyframes undoIn { from { opacity: 0; transform: translate(-50%, -6px); } to { opacity: 1; transform: translate(-50%, 0); } }
#undo[hidden] { display: none; }
#undo button { background: none; border: 0; color: var(--mustard); font-weight: 800; cursor: pointer; padding: 4px; }
@media (prefers-reduced-motion: reduce) { .item.swipe .face { transition: none; } }
.item input, .item select, .proj input, .proj textarea { border: 2px solid var(--ink); border-radius: 10px; padding: 6px 8px; background: var(--white); }
.proj { margin-top: 14px; }
.proj > .head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.proj > .head h3 { margin: 0; font-size: 18px; }
.projrow .open b { font-size: 17px; }
.proj .list { margin: 8px 0 0 14px; padding-left: 12px; border-left: 3px dashed rgba(32,32,32,.25); }
.empty { color: var(--muted); font-style: italic; padding: 4px 0; }
.chathead { display: flex; align-items: center; gap: 10px; padding: 12px 0 0; }
.chathead h2 { margin: 0; font-size: 19px; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tag { display: inline-block; font-size: 11px; font-weight: 800; border: 2px solid var(--ink); border-radius: 99px; padding: 1px 8px; margin-right: 4px; background: var(--white); }
.tag.on { background: var(--green); color: #fff; } .tag.wait { background: var(--mustard); }
/* ---- thread ------------------------------------------------------------- */
#thread { padding: 16px 0 200px; display: flex; flex-direction: column; gap: 14px; }
/* 12-01 (Butch: "add time stamps to chats when you swipe over"): swipe left (or scroll sideways on
   a trackpad) and every message slides over to show when it was sent, like iMessage */
#thread { transition: transform .22s ease-out; touch-action: pan-y; }
#thread.peeking { transition: none; }
#thread > .msg { position: relative; }
#thread > .msg[data-time]::after { content: attr(data-time); position: absolute; right: -76px; top: 50%; transform: translateY(-50%);
  width: 68px; text-align: left; font-size: 12px; font-weight: 600; color: var(--muted); white-space: nowrap; pointer-events: none; }
.msg.new { animation: rise .3s ease-out; }
@keyframes rise { from { transform: translateY(10px); opacity: 0; } to { transform: none; opacity: 1; } }
.msg.user { align-self: flex-end; max-width: 86%; background: var(--sky); border: var(--bw) solid var(--ink);
  border-radius: 18px 18px 4px 18px; padding: 10px 14px; white-space: pre-wrap; font-weight: 500; }
[data-theme="mono"] .msg.user { background: #f2f2f2; }
.kitbar { height: 6px; margin: 0 14px 10px; border-radius: 3px; background: rgba(0,0,0,.12); overflow: hidden; }
.kitbar i { display: block; height: 100%; width: 3%; background: var(--mustard, #e8b931); transition: width .4s; }
/* 12-02 (Butch): edit a message after the answer finishes or is stopped */
.msg.user .edit-msg { display: block; margin: 4px 0 -4px auto; background: none; border: 0; padding: 4px 0 4px 10px;
  font: inherit; font-size: 12px; font-weight: 700; color: var(--ink); opacity: .55; cursor: pointer; white-space: nowrap; }
.msg.user .edit-msg:hover { opacity: 1; text-decoration: underline; }
.msg.user.editing { width: 86%; white-space: normal; }
.msg.user textarea { width: 100%; box-sizing: border-box; min-height: 64px; resize: vertical; font: inherit; font-weight: 500;
  border: var(--bw) solid var(--ink); border-radius: 10px; padding: 8px 10px; background: #fff; color: #202020; }
.msg.user .edit-row { display: flex; gap: 8px; justify-content: flex-end; margin-top: 8px; }
.msg.user .edit-note { font-size: 12px; opacity: .65; margin-top: 6px; }
.msg.bot { display: flex; gap: 14px; align-items: flex-start; max-width: 100%; }
/* answers use more of the screen (Butch 11-24): the chat runs wider on desktop, phones get a small
   fox and thin margins so the text takes nearly the full width */
main#v-chat.wrap { max-width: 1120px; }
body[data-view="chat"] footer.composer .wrap { max-width: 1120px; }
.av { width: 54px; flex: none; }
.av .fox { width: 54px; }
.msg.bot > .col { min-width: 0; flex: 1; }
.who { font-size: 12px; color: var(--muted); font-weight: 700; margin-bottom: 3px; }
.body { white-space: normal; overflow-wrap: anywhere; }
.body > :first-child { margin-top: 0; } .body > :last-child { margin-bottom: 0; }
.body p, .body ul, .body ol, .body blockquote, .body pre, .body .tablewrap { margin: 0 0 .6em; }
.body ul, .body ol { padding-left: 1.3em; } .body li { margin: .15em 0; }
.body h1, .body h2, .body h3, .body h4 { font-family: Rockwell, Georgia, serif; margin: .7em 0 .3em; line-height: 1.2; }
.body h1 { font-size: 1.3em; } .body h2 { font-size: 1.18em; } .body h3, .body h4 { font-size: 1.05em; }
.body code { font: .9em ui-monospace, Menlo, Consolas, monospace; background: rgba(0,0,0,.07); padding: .1em .35em; border-radius: 5px; }
.body pre { position: relative; background: #1f2321; color: #eef3ef; padding: 12px 14px; border-radius: 12px; overflow: auto; }
.body pre code { background: none; padding: 0; color: inherit; white-space: pre; }
.body .codecopy { position: absolute; top: 6px; right: 6px; font: 600 12px system-ui, sans-serif; border: 0; border-radius: 8px; padding: 4px 8px; background: #3a4440; color: #fff; cursor: pointer; }
.body blockquote { border-left: 4px solid rgba(0,0,0,.2); padding-left: .8em; opacity: .9; }
.body .tablewrap { overflow-x: auto; }
.body table { border-collapse: collapse; font-size: .95em; }
.body th, .body td { border: 1px solid rgba(0,0,0,.18); padding: 5px 9px; text-align: left; vertical-align: top; }
.body th { background: rgba(0,0,0,.06); }
.body a { color: inherit; text-decoration: underline; }
.body hr { border: 0; border-top: 1px solid rgba(0,0,0,.18); margin: .8em 0; }
.say .step { font-size: 12px; font-weight: 800; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
.say .sub { color: var(--muted); font-size: 14px; margin-top: 4px; }
.building { display: inline-flex; align-items: center; gap: 8px; font-weight: 700; color: var(--muted); }
.dots i { display: inline-block; width: 7px; height: 7px; margin: 0 2px; border-radius: 50%; background: var(--ink); animation: bounce 1s infinite; }
.dots i:nth-child(2) { animation-delay: .15s; } .dots i:nth-child(3) { animation-delay: .3s; }
@keyframes bounce { 0%, 80%, 100% { transform: translateY(0); } 40% { transform: translateY(-6px); } }
.brief { border: var(--bw) dashed var(--ink); border-radius: var(--r); background: var(--white); padding: 12px 14px; }
.brief h3 { margin: 0 0 6px; font-size: 16px; }
.brief textarea { width: 100%; min-height: 130px; border: 2px solid var(--ink); border-radius: 10px; padding: 8px 10px;
  background: var(--paper); resize: vertical; line-height: 1.45; }
.brief textarea[readonly] { background: transparent; border-color: transparent; resize: none; padding: 0; }
.crew { border-radius: var(--r); border: var(--bw) solid var(--ink); background: var(--card); box-shadow: var(--pop); overflow: hidden; }
.crew .band { background: repeating-linear-gradient(-45deg, var(--mustard) 0 12px, #f8d978 12px 24px);
  border-bottom: var(--bw) solid var(--ink); padding: 8px 12px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
[data-theme="mono"] .crew .band { background: #f2f2f2; }
.crew .band.processing, .crew .band.queued, .crew .band.waiting { background-size: 33.94px 33.94px;
  background-image: repeating-linear-gradient(-45deg, var(--mustard) 0 12px, #f8d978 12px 24px); animation: stripes 1.1s linear infinite; }
@keyframes stripes { from { background-position: 0 0; } to { background-position: 33.94px 0; } }
.crew .band.ready { background: var(--green); color: #fff; }
.crew .meanwhile { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin: 8px 0 2px; font-size: 14px; color: var(--muted); }
.crew .band.failed, .crew .band.cancelled { background: var(--coral); }
.crew .st { font-family: var(--display); font-weight: 800; font-size: 15px; }
.crew .inner { padding: 10px 14px 12px; }
.track { list-style: none; margin: 4px 0 8px; padding: 0; display: flex; gap: 4px; flex-wrap: wrap; }
.track li { flex: 1; min-width: 92px; font-size: 12px; font-weight: 800; text-align: center; padding: 6px 4px;
  border: 2px solid var(--ink); border-radius: 10px; background: var(--white); color: var(--muted); transition: background .3s; }
.track li.done { background: var(--green); color: #fff; }
.track li.now { background: var(--mustard); color: var(--ink); }
details.why summary { cursor: pointer; font-weight: 700; font-size: 14px; }
details.why p { margin: 6px 0 0; font-size: 14px; color: var(--muted); }
#homebox { padding-bottom: 170px; }
footer.composer { position: fixed; left: 0; right: 0; bottom: 0; z-index: 5; padding: 20px 0 12px;
  background: linear-gradient(transparent, var(--bg) 26%); }
form.ask { display: flex; gap: 8px; background: var(--white); border: var(--bw) solid var(--ink);
  border-radius: 20px; padding: 6px; box-shadow: var(--pop); }
form.ask:focus-within { outline: 3px solid var(--sky); outline-offset: 3px; }
form.ask textarea { flex: 1; border: 0; background: transparent; resize: none; font: inherit; color: var(--ink);
  padding: 9px 10px; min-height: 46px; max-height: 160px; outline: none; }
/* ---- Scout in the corner ------------------------------------------------ */
#clippy { position: fixed; right: 14px; bottom: 96px; z-index: 8; display: flex; flex-direction: column; align-items: flex-end; gap: 4px; pointer-events: none; }
#clippy.low { bottom: 16px; }
body.on-home #clippy:not(.talking) { display: none !important; }
.homejoin { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; justify-content: center; max-width: 560px; margin: 4px auto 10px; padding: 10px 14px; border-radius: 14px; background: rgba(46,160,90,.08); border: 1px solid rgba(46,160,90,.25); }
.homejoin .hj-t { flex: 1 1 260px; font-size: 14px; opacity: .85; }
.homejoin .btn { white-space: nowrap; }
.homehint { display: block; margin: 6px auto 0; opacity: .7; font-size: 14px; }
#clippy .fox { width: 74px; pointer-events: auto; cursor: pointer; background: none; border: 0; padding: 0; }
#clippy .fox img { width: 74px; display: block; }
#clip-b { pointer-events: auto; max-width: min(260px, calc(100vw - 28px)); background: var(--white); border: var(--bw) solid var(--ink);
  border-radius: 18px 18px 4px 18px; padding: 10px 30px 10px 12px; box-shadow: var(--pop); font-weight: 600; font-size: 14px;
  position: relative; margin-right: 30px; animation: pop .25s ease-out; }
#clip-b[hidden] { display: none; }
#clip-x { position: absolute; top: 2px; right: 2px; width: 28px; height: 28px; border: 0; background: none; font-size: 18px; line-height: 1; cursor: pointer; }
@media (max-width: 520px) { #clippy .fox, #clippy .fox img { width: 56px; } }
#toast { position: fixed; left: 50%; top: 74px; z-index: 30; max-width: calc(100vw - 24px); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 15px; display: none; align-items: center; gap: 10px;
  transform: translateX(-50%); background: var(--green); color: #fff; border: var(--bw) solid var(--ink);
  border-radius: 18px; padding: 8px 16px 8px 8px; font-family: var(--display); font-weight: 900; box-shadow: var(--pop); cursor: pointer; }
#toast img { width: 40px; }
/* ---- welcome / device check -------------------------------------------- */
.steps { list-style: none; padding: 0; margin: 14px 0 0; display: flex; flex-direction: column; gap: 9px; }
.steps li { display: flex; gap: 10px; align-items: center; color: var(--muted); font-weight: 600; }
.steps .ic { width: 26px; height: 26px; border-radius: 50%; border: var(--bw) solid var(--ink); background: var(--white);
  display: inline-flex; align-items: center; justify-content: center; font-size: 12px; flex: none; font-weight: 900; transition: background .3s; }
.steps li.done { color: var(--ink); } .steps li.done .ic { background: var(--green); color: #fff; }
.steps li.now { color: var(--ink); } .steps li.now .ic { background: var(--mustard); position: relative; }
/* 11-27 (Butch: "progress loading rings on all the steps so people don't think it's stuck") */
.steps li.now .ic::after { content: ''; position: absolute; inset: -6px; border-radius: 50%; border: 3px solid transparent;
  border-top-color: var(--green); border-right-color: var(--green); animation: ndc-spin 0.9s linear infinite; }
@keyframes ndc-spin { to { transform: rotate(360deg); } }
/* 11-27 (Butch): once a step can measure its progress, the spinning ring becomes a ring that fills */
.steps li.now.fill .ic::after { animation: none; border: none; inset: -6px;
  background: conic-gradient(var(--green) calc(var(--p) * 1%), rgba(0,0,0,.12) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 4px), #000 calc(100% - 3px));
          mask: radial-gradient(farthest-side, transparent calc(100% - 4px), #000 calc(100% - 3px));
  transition: background .4s; }
@media (prefers-reduced-motion: reduce) { .steps li.now .ic::after { animation-duration: 3s; } }
.steps .took { color: var(--muted); font-weight: 600; font-size: 12px; margin-left: 6px; }
.pulse { cursor: pointer; }
.steps li.err { color: var(--bad); } .steps li.err .ic { background: var(--coral); }
.bar { height: 14px; border: var(--bw) solid var(--ink); border-radius: 99px; overflow: hidden; margin-top: 6px; background: var(--white); }
.bar i { display: block; height: 100%; width: 0; transition: width .4s;
  background: repeating-linear-gradient(-45deg, var(--orange) 0 10px, #f79a55 10px 20px); }
.big-cta { font-size: 20px; padding: 14px 26px; }
#setup-strip { position: sticky; top: 63px; z-index: 5; display: flex; align-items: center; gap: 8px; width: 100%; border: 0;
  border-bottom: var(--bw) solid var(--ink); background: var(--mustard); padding: 6px 16px; font-weight: 800; font-size: 14px;
  text-align: left; overflow: hidden; min-height: 40px; }
#setup-strip[hidden] { display: none; }
#setup-strip .gearspin { width: 34px; height: 24px; }
#setup-strip #strip-t { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#setup-strip .strip-more { text-decoration: underline; font-weight: 700; font-size: 13px; }
#setup-strip #strip-bar { position: absolute; left: 0; bottom: 0; height: 4px; background: var(--orange); transition: width .4s; }
#setup-strip.done { background: var(--green); color: #fff; } #setup-strip.done .gearspin { display: none; }
#setup-strip.err { background: var(--coral); } #setup-strip.err .gearspin { display: none; }
#setup-strip.paused { background: var(--sky); } #setup-strip.paused .gearspin .g1, #setup-strip.paused .gearspin .g2 { animation-play-state: paused; }
#clippy .confetti { left: auto; right: 40px; top: auto; bottom: 60px; }
.gearspin { width: 54px; height: 37px; flex: none; }
.gearspin path, .gearspin circle { fill: var(--mustard); stroke: var(--ink); stroke-width: 1.6; stroke-linejoin: round; }
.gearspin circle { fill: var(--card); }
.gearspin .g1 { transform-origin: 23.5px 20.5px; } .gearspin .g2 { transform-origin: 48px 30px; }
.gearspin.on .g1 { animation: spin 2.4s linear infinite; } .gearspin.on .g2 { animation: spin 1.6s linear infinite reverse; }
@keyframes spin { to { transform: rotate(360deg); } }
.hero { position: relative; }
.confetti { position: absolute; left: 70px; top: 60px; width: 0; height: 0; pointer-events: none; }
.confetti i { position: absolute; width: 9px; height: 13px; border-radius: 2px; animation: burst 1.6s cubic-bezier(.2,.7,.4,1) forwards; }
@keyframes burst { 0% { transform: translate(0, 0) rotate(0); opacity: 1; } 70% { opacity: 1; }
  100% { transform: translate(var(--dx), calc(var(--dy) + 260px)) rotate(var(--r)); opacity: 0; } }
.anim-hooray { animation: hooray .7s ease-out 2; }
@keyframes hooray { 0%, 100% { transform: translateY(0); } 40% { transform: translateY(-16px); } }
html.calm .confetti { display: none; }
@media (prefers-reduced-motion: reduce) { .confetti { display: none; } }
details.log pre { background: var(--white); border: 2px solid var(--ink); border-radius: 10px; padding: 10px;
  font-size: 12px; white-space: pre-wrap; max-height: 240px; overflow: auto; }
/* ---- map + gear ---------------------------------------------------------- */
.pagehead { display: flex; align-items: flex-end; gap: 10px; padding: 18px 0 8px; }
.pagehead .fox { width: 96px; } .pagehead h2 { margin: 0; font-size: 26px; }
svg.map { width: 100%; height: auto; display: block; border: var(--bw) solid var(--ink); border-radius: var(--r); background: #bfe3f2; box-shadow: var(--pop); }
[data-theme="mono"] svg.map { background: #f4f4f4; }
.land { fill: #f3dfae; stroke: var(--ink); stroke-width: 3; stroke-linejoin: round; }
[data-theme="mono"] .land { fill: #fff; }
.grid { stroke: rgba(32, 32, 32, .12); stroke-dasharray: 3 7; }
.trail { fill: none; stroke: var(--orange); stroke-width: 3; stroke-dasharray: 8 8; animation: march 1.6s linear infinite; }
@keyframes march { to { stroke-dashoffset: -32; } }
.camp-ring { fill: none; stroke: var(--green); stroke-width: 3; transform-box: fill-box; transform-origin: center; animation: camp 2.2s ease-out infinite; }
@keyframes camp { from { transform: scale(.4); opacity: 1; } to { transform: scale(2.2); opacity: 0; } }
table.regions { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 14px; }
table.regions th, table.regions td { text-align: left; padding: 7px 6px; border-bottom: 2px dashed rgba(32, 32, 32, .2); }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0; }
.badge { border: var(--bw) solid var(--ink); border-radius: 99px; padding: 5px 12px; background: var(--mustard); font-weight: 800; font-size: 13px; }
.gears { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
.gear h3 { margin: 0 0 4px; font-size: 17px; }
.gear.this { background: #fff3c4; }
/* 12-01 (Butch: "whole gear page is too cluttered visually"): one line per device, extras fold away */
.glist { display: grid; gap: 2px; margin-top: 8px; }
.grow { border-radius: 10px; }
.grow > summary { list-style: none; cursor: pointer; display: grid; grid-template-columns: 1fr auto auto; gap: 10px; align-items: center; padding: 7px 8px; }
.grow > summary::-webkit-details-marker, details.fold > summary::-webkit-details-marker { display: none; }
.grow.this > summary { background: #fff3c4; border-radius: 10px; }
.grow .what { font-size: 13px; color: var(--muted); }
.grow .note { padding: 0 8px 8px; }
details.fold > summary { list-style: none; cursor: pointer; font-weight: 800; display: flex; justify-content: space-between; align-items: center; }
details.fold > summary::after { content: '+'; font-size: 20px; line-height: 1; }
details.fold[open] > summary::after { content: '–'; }
details.fold > .inner { margin-top: 10px; }
.gear-foot { text-align: center; margin: 18px 0 8px; font-size: 14px; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
"""

JS = r"""
const $ = (s) => document.querySelector(s);
const fox = (pose) => '/static/fox/' + pose + '.webp';
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
};
// Every request this page makes to its own host carries the invite code. Some iPhones never
// keep the invite cookie (11-22: joined fine over the socket, but status said "offline" and
// chats failed, because every plain request came back 401 without the cookie).
(() => {
  const f = window.fetch.bind(window);
  window.fetch = (u, o) => {
    try {
      const url = typeof u === 'string' ? u : (u && u.url) || '';
      const own = url.startsWith('/') ? !url.startsWith('//') : url.startsWith(location.origin + '/');
      const t = own ? token() : '';
      if (t) {
        o = Object.assign({}, o);
        const h = new Headers(o.headers || (typeof u !== 'string' && u ? u.headers : undefined));
        if (!h.has('X-NDC-Token')) h.set('X-NDC-Token', t);
        o.headers = h;
      }
    } catch (e) {}
    return f(u, o);
  };
})();
const devId = () => { try { return localStorage.getItem('qm_dev') || ''; } catch (e) { return ''; } };   // read fresh: created on first join
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const uid = () => Math.random().toString(36).slice(2, 10);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function el(tag, cls, parent, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; }
function ago(t) { const s = Math.max(0, (Date.now() - t) / 1000); if (s < 60) return 'just now'; if (s < 3600) return Math.floor(s / 60) + ' min ago'; if (s < 86400) return Math.floor(s / 3600) + ' h ago'; return Math.floor(s / 86400) + ' d ago'; }
async function post(url, body) {
  const hd = { 'Content-Type': 'application/json', 'X-NDC-Device': devId() };
  if (typeof WK !== 'undefined' && WK.started && !isOnline() && WK.cls !== 'err') hd['X-NDC-Joining'] = '1';   // setup still running
  const r = await fetch(url, { method: 'POST', headers: hd, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(j.error || ('HTTP ' + r.status)); e.retry_s = j.retry_s || 0; throw e; }
  return j;
}
// ---- look -----------------------------------------------------------------
function applyLook() {
  document.documentElement.dataset.theme = store.get('ndc_theme', 'frontier');
  document.documentElement.classList.toggle('calm', !!store.get('ndc_calm', false));
  document.documentElement.dataset.bg = store.get('ndc_bg', 'mint');
  for (const b of document.querySelectorAll('#bg-pick button')) b.setAttribute('aria-pressed', String(b.dataset.bg === store.get('ndc_bg', 'mint')));
  const t = $('#set-theme'); if (t) t.textContent = store.get('ndc_theme', 'frontier') === 'frontier' ? 'Switch to monochrome' : 'Switch to full color';
  const m = $('#set-motion'); if (m) m.textContent = store.get('ndc_calm', false) ? 'Turn animations on' : 'Calm mode (no animations)';
  const q = $('#set-quotes'); if (q) q.textContent = store.get('ndc_quotes', true) ? 'Turn off Scout’s tips and quotes' : 'Turn on Scout’s tips and quotes';
}
window.toggleTheme = () => { store.set('ndc_theme', store.get('ndc_theme', 'frontier') === 'frontier' ? 'mono' : 'frontier'); applyLook(); };
window.toggleWhy = (on) => {
  const p = $('#why-pop'), b = $('#why-btn'); const show = on === undefined ? p.hidden : on;
  p.style.top = (document.querySelector('header.top').getBoundingClientRect().bottom + 12) + 'px';
  p.hidden = !show; b.setAttribute('aria-expanded', String(show));
};
document.addEventListener('pointerdown', (e) => { const p = $('#why-pop'); if (p && !p.hidden && !e.target.closest('#why-pop, #why-btn')) toggleWhy(false); }, true);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { const p = $('#why-pop'); if (p && !p.hidden) toggleWhy(false); } });
window.setBg = (b) => { store.set('ndc_bg', b); applyLook(); };
window.toggleCalm = () => { store.set('ndc_calm', !store.get('ndc_calm', false)); applyLook(); };
applyLook();
// ---- saved chats + projects (this device only) ------------------------------
let DB = store.get('ndc_db', null);
if (!DB) {
  DB = { chats: {}, projects: {} };
  const old = store.get('ndc_conv2', null);   // V2's single chat becomes the first chat
  if (old && old.msgs && old.msgs.length) {
    const first = old.msgs.find((m) => m.role === 'user');
    DB.chats[old.id || uid()] = { id: old.id || uid(), title: first ? first.content.slice(0, 48) : 'Earlier chat', project: null,
      created: Date.now(), updated: Date.now(), version: old.version || 0, build: null,
      msgs: old.msgs.map((m) => m.role === 'user' ? { kind: 'user', content: m.content } : Object.assign({}, m, { kind: m.mode === 'heavy' ? 'crew' : 'scout' })) };
  }
}
for (const c of Object.values(DB.chats)) c.msgs.forEach((m) => { if (!m.key) m.key = uid(); });
const save = () => store.set('ndc_db', DB);
const chatsSorted = (proj) => Object.values(DB.chats).filter((c) => proj === undefined || (c.project || null) === proj).sort((a, b) => b.updated - a.updated);
function newChat(project) {
  const c = { id: uid(), title: 'New chat', project: project || null, created: Date.now(), updated: Date.now(), version: 0, build: null, msgs: [] };
  DB.chats[c.id] = c; save(); return c;
}
const touch = (c) => { c.updated = Date.now(); save(); };
// ---- status -----------------------------------------------------------------
let ST = null;
async function refresh() {
  try { ST = await (await fetch('/friends/status?dev=' + encodeURIComponent(devId()), { cache: 'no-store' })).json(); }
  catch (e) { ST = null; }
  paintPulse();
  if (ST && ST.demo) document.querySelectorAll('.demo').forEach((d) => { d.style.display = 'block'; });
  standbyCheck();
  paintMap(); paintGear(); paintCrew(); if (VIEW === 'welcome') paintWelcome();
}
// A device the crew does not need right now (the crew already has its layers, or
// this device's memory is too small for one) waits on standby. It never gets layers,
// so the engine never says "ready": the host's status says so instead (11-21: an
// iPhone sat on "connecting…" while it was already in and counted as contributing).
function standbyCheck() {
  if (!WK.started || isOnline() || !ST || !ST.me || !ST.me.eligible) return;
  const mine = (ST.gear || []).find((g) => g.this);
  if (!mine || mine.state !== 'standby') return;
  WK.standby = true; WK.cls = ''; WK.phase = 'online'; WK.pct = 100; WK.reconnecting = 0;
  // Decision #180: a device too small or slow for a real share of the model never
  // carries layers (it would slow every answer); say so plainly
  WK.now = mine.no_layers
    ? (/math check/.test(mine.no_layers)
        ? 'On standby: this device’s results didn’t match the crew’s check, so it sits out for a day. Updating the browser often fixes it.'
        : 'On standby: this device is smaller or slower than the crew needs for a part of the model, so it stays ready without slowing anyone’s answers.')
    : 'On standby: the crew has what it needs right now, and this device steps in when it’s needed.';
  if (!WK.cheered) { WK.cheered = true; if (!WK.quiet) { if (VIEW === 'welcome') paintWelcome(); cheer(); } afterOnline(); }
  paintStrip(); paintPulse();
}
setInterval(refresh, 4000);
// Home: is the crew ready, and if not, how far along (11-21: Home said nothing
// while the 30B loaded onto a PC for minutes)
// The big Scout on Home (new art 11-21, three frames from Butch): blinks every few
// seconds, raises his hat when you arrive and now and then. Calm mode: still.
const HERO = ['/static/fox/hero_1.webp', '/static/fox/hero_2.webp', '/static/fox/hero_3.webp'];
for (const u of HERO) { const i = new Image(); i.src = u; }      // no flicker on the first swap
function heroFrame(n, ms) {
  const f = $('#hero-fox'); if (!f || document.documentElement.classList.contains('calm')) return;
  f.src = HERO[n]; clearTimeout(heroFrame.h); heroFrame.h = setTimeout(() => { f.src = HERO[0]; }, ms);
}
(function heroLife() {
  setTimeout(() => {
    if (VIEW === 'home' && !document.hidden) { if (Math.random() < 0.18) heroFrame(2, 1100); else heroFrame(1, 160); }
    heroLife();
  }, 3200 + Math.random() * 3800);
})();
function crewName(m) { return (m || '').replace(/-2507|-AWQ|-Instruct/g, '').replace('Qwen3-', 'Qwen3 '); }
function paintCrew() {
  const box = $('#crewcard'); if (!box) return;
  const c = ST && ST.crew; if (!c) { box.hidden = true; return; }
  // ready: the card gets out of the way (Butch 11-21, room on phones); if you watched
  // it load, "Crew ready" shows for a few seconds first
  if (c.available) {
    if (paintCrew.wasLoading) { paintCrew.wasLoading = false; paintCrew.readyUntil = Date.now() + 6000; }
    if (Date.now() > (paintCrew.readyUntil || 0)) { box.hidden = true; box.dataset.html = ''; return; }
  } else paintCrew.wasLoading = true;
  box.hidden = false;
  let html;
  if (c.available) {
    html = `<b>✓ Crew ready</b> <span class="note">${esc(crewName(c.model))} on friends’ devices</span>`;
  } else if (c.loading) {
    const L = c.loading, eta = L.eta_s == null ? '' : L.eta_s > 90 ? ` · about ${Math.round(L.eta_s / 60)} min left` : ' · almost there';
    const n = L.devices.length;
    html = `<b>The crew is getting ready: ${L.pct}%</b> <span class="note">${esc(crewName(c.model))} is loading onto ${n > 1 ? n + ' friends’ devices at once' : 'friends’ devices'}${eta}</span>
      <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${L.pct}" aria-label="Crew loading"><i style="width:${L.pct}%"></i></div>
      <span class="note">The first load takes a while. Go brew some coffee, dust off the Bible and ponder why we don’t tar and feather politicians anymore. Devices keep their layers, so later loads are much faster. Scout can still answer quick questions meanwhile.</span>`;
  } else {
    html = `<b>The crew is warming up</b> <span class="note">${esc(c.why || 'waiting for friends’ devices')}.${ST.scout && ST.scout.available ? ' Scout can still answer quick questions.' : ' Questions wait for it and go out the moment it’s ready.'}</span>`;
  }
  if (box.dataset.html !== html) { box.dataset.html = html; box.innerHTML = html; }
  box.className = 'crewcard ' + (c.available ? 'ok' : 'wait');
}
function paintPulse() {
  const c = ST && ST.counts, p = $('#pulse'); if (!p) return;
  const html = c ? `<i class="${c.online ? 'on' : ''}"></i>${c.online} friend${c.online === 1 ? '' : 's'}${isOnline() ? '<span class="long"> · you’re helping</span>' : ''}` : '<i></i>offline';
  if (p.dataset.html !== html) { p.dataset.html = html; p.innerHTML = html; }
}
// ---- Scout in the corner ------------------------------------------------------
let clipLast = null;
function clip(text, pose = 'front', ms = 7000, force) {
  const b = $('#clip-b'), img = $('#clip-img');
  // in a chat on a narrow screen Scout is already talking in the thread; a corner bubble would cover it
  // (same on Home on a phone: the big Scout at the top is already talking)
  if (!force && (VIEW === 'chat' || (VIEW === 'home' && innerWidth < 700)) && innerWidth < 1200) return;
  clipLast = { text, pose };
  $('#clip-t').textContent = text; b.hidden = false; $('#clippy').classList.add('talking');
  b.style.animation = 'none'; void b.offsetWidth; b.style.animation = '';
  if (!img.src.endsWith('/' + pose + '.webp')) img.src = fox(pose);
  clearTimeout(clip.h); if (ms) clip.h = setTimeout(() => { b.hidden = true; $('#clippy').classList.remove('talking'); }, ms);
}
// 12-02 (Butch: "besides quotes have scout give some tips... we do have a lot going in here"): what
// the app does today, in order (each idle turn shows the next one, alternating with a quote)
// 12-02 (Butch: a working donate button): the page's Ko-fi link; empty = no button anywhere
const DONATE_URL = 'https://ko-fi.com/nodatacentersjustfriends';
const TIPS = [
  'Quick questions I answer myself. Bigger ones go to the crew: friends’ devices pooled together, no data center anywhere.',
  'Flip on Deep, next to Send, for big questions. The crew splits them into parts it answers at once, then writes one brief.',
  'Deep Brief has two efforts: tap ▾ next to Deep. Short is quicker; Full writes longer parts.',
  'Say “ask the crew” to send something to the crew, or “just you, Scout” for a quick answer from me.',
  'Tap Edit under any of your messages to change it and ask again, once the answer finishes or after you stop it.',
  'The square button next to Send stops an answer partway.',
  'Follow-ups keep the whole chat in mind, so you can just say “shorter” or “now for a family of four”.',
  'Ask for a plan “as a table”, then tap Download .csv under the answer to open it in a spreadsheet.',
  'Tap “Crew model” to see what the crew runs now and the bigger models that unlock as more friends join.',
  'On a quick enough device I run right here, so quick answers never leave it.',
  'Contribute my device lends a little of its power while this page is open. That’s what opens the crew to you.',
  'Helping only counts while this page is open. On a computer, leaving the tab in the background is fine.',
  'Your chats live on this device only. Projects keep related chats together.',
  'Tired of my tips and quotes? There’s a switch for them under Gear.',
].concat(DONATE_URL ? ['No company pays for this. If it helps you, you can buy the crew a coffee under Gear.'] : []);

// Idle quotes (Butch 11-21): after 30 s with no taps, typing or scrolling, Scout
// shares a line on liberty and authority. Only quotes whose wording and author
// are well documented (famous misattributions are left out on purpose).
const QUOTES = [
  // 12-02: Butch's reviewed list (took four out, added one)
  ['Society in every state is a blessing, but government even in its best state is but a necessary evil.', 'Thomas Paine, Common Sense (1776)'],
  ['I hold it that a little rebellion now and then is a good thing.', 'Thomas Jefferson, letter to James Madison (1787)'],
  ['The tree of liberty must be refreshed from time to time with the blood of patriots and tyrants.', 'Thomas Jefferson, letter to William Stephens Smith (1787)'],
  ['Whenever any Form of Government becomes destructive of these ends, it is the Right of the People to alter or to abolish it.', 'Declaration of Independence (1776)'],
  ['Those who would give up essential Liberty, to purchase a little temporary Safety, deserve neither Liberty nor Safety.', 'Benjamin Franklin (1755)'],
  ['I heartily accept the motto, “That government is best which governs least.', 'Henry David Thoreau, Civil Disobedience (1849)'],
  ['Under a government which imprisons any unjustly, the true place for a just man is also a prison.', 'Henry David Thoreau, Civil Disobedience (1849)'],
  ['Power tends to corrupt, and absolute power corrupts absolutely.', 'Lord Acton, letter to Bishop Creighton (1887)'],
  ['Government is the great fiction through which everybody endeavors to live at the expense of everybody else.', 'Frédéric Bastiat, “The State” (1848)'],
  ['A man is no less a slave because he is allowed to choose a new master once in a term of years.', 'Lysander Spooner, No Treason (1870)'],
  ['To be governed is to be watched, inspected, spied upon, directed, law-driven, numbered, regulated…', 'Pierre-Joseph Proudhon, General Idea of the Revolution (1851)'],
  ['The State is a gang of thieves writ large.', 'Murray Rothbard, Anatomy of the State (1974)'],
  ['Justice being taken away, then, what are kingdoms but great robberies?', 'Augustine of Hippo, City of God IV.4'],
  ['Because I do it with a petty ship, I am called a robber, while you who do it with a great fleet are styled emperor.', 'a captured pirate to Alexander, in Augustine’s City of God IV.4'],
  ['We ought to obey God rather than men.', 'Peter and the apostles, Acts 5:29'],
  ['Nothing is more foreign to us than the state.', 'Tertullian, Apology 38'],
  ['He will take your sons, and appoint them for himself… and ye shall cry out in that day because of your king.', '1 Samuel 8, Samuel’s warning about kings'],
  ['Every man has a property in his own person: this nobody has any right to but himself.', 'John Locke, Second Treatise of Government (1689)'],
  ['The natural progress of things is for liberty to yield, and government to gain ground.', 'Thomas Jefferson, letter to Edward Carrington (1788)'],
  ['War is peace. Freedom is slavery. Ignorance is strength.', 'George Orwell, 1984 (1949)'],
  ['Who controls the past controls the future: who controls the present controls the past.', 'George Orwell, 1984 (1949)'],
  ['Freedom is the freedom to say that two plus two make four. If that is granted, all else follows.', 'George Orwell, 1984 (1949)'],
  ['If you want a picture of the future, imagine a boot stamping on a human face — for ever.', 'George Orwell, 1984 (1949)'],
  ['Political language… is designed to make lies sound truthful and murder respectable, and to give an appearance of solidity to pure wind.', 'George Orwell, “Politics and the English Language” (1946)'],
  ['The madman is not the man who has lost his reason. The madman is the man who has lost everything except his reason.', 'G.K. Chesterton, Orthodoxy (1908)'],
  ['Let us be warned from this: the religion of the future will not be a mere cult or sect, but a powerful and profound religion thats absolutely convincing to the mind and heart of modern man.', 'Seraphim Rose, Orthodoxy and the Religion of the Future'],
  ['If you give up on the Living God, the throne is not going to remain empty.', 'Orthodoxy and the Religion of the Future (Seraphim Rose)'],
  ['A simple man with Scripture has more authority than the Pope or a council.', 'Martin Luther'],
  ['No government can guarantee security. It can only tax production and gradually crush the power to pay taxes. It only uses up the gains of the past and postpones the developments of the future.', 'Henry Ford'],
  ['No data centers. Just friends.', 'Scout'],
];
let idleT = null, lastQuote = -1, heroQuoteUntil = 0;
// on a phone the corner Scout stays out of the way on Home, so the big Scout says
// the quote in his own bubble for a while, then goes back to his usual line (Butch 11-21)
function heroQuote(q, who, tip = false) {
  const h = $('#home-h1'), p = $('#home-p'), sec = h && h.closest('.hero'); if (!h) return;
  heroQuoteUntil = Date.now() + 11000;
  h.textContent = tip ? q : '“' + q + '”'; p.textContent = tip ? who : '— ' + who; sec.classList.add('quoting');
  heroFrame(2, 1100);
  setTimeout(() => { heroQuoteUntil = 0; sec.classList.remove('quoting'); paintStrip(); }, 11000);
}
function idleQuote() {
  clearTimeout(idleT);
  idleT = setTimeout(() => {
    // not while typing, mid-setup narration, in a chat on a phone, or with a tip already up
    const busy = document.body.classList.contains('typing') || !$('#clip-b').hidden || document.hidden ||
                 VIEW === 'welcome' || (VIEW === 'chat' && innerWidth < 1200) || !store.get('ndc_quotes', true);
    if (!busy) {
      // 12-02: a tip, then a quote, then the next tip (tips in order, remembered across visits)
      idleQuote.n = (idleQuote.n || 0) + 1;
      const tipTurn = idleQuote.n % 2 === 1;
      if (tipTurn) {
        const t = store.get('ndc_tip_i', 0) % TIPS.length; store.set('ndc_tip_i', t + 1);
        if (VIEW === 'home' && $('#home-h1')) heroQuote(TIPS[t], 'Scout’s tip', true);
        else clip(TIPS[t], 'happy', 11000, true);
      } else {
        let i; do { i = Math.floor(Math.random() * QUOTES.length); } while (i === lastQuote && QUOTES.length > 1);
        lastQuote = i;
        if (VIEW === 'home' && $('#home-h1')) heroQuote(QUOTES[i][0], QUOTES[i][1]);
        else clip('“' + QUOTES[i][0] + '” — ' + QUOTES[i][1], 'clever', 11000, true);
      }
    }
    idleQuote();
  }, 30000);   // after 30 s of nothing (Butch 11-21)
}
for (const ev of ['pointerdown', 'keydown', 'scroll']) document.addEventListener(ev, () => { if (idleT) idleQuote(); }, { passive: true, capture: true });
window.toggleQuotes = () => { store.set('ndc_quotes', !store.get('ndc_quotes', true)); applyLook(); };
function clipTap() { clip(clipLast && !$('#clip-b').hidden ? TIPS[Math.floor(Math.random() * TIPS.length)] : (clipLast ? clipLast.text : TIPS[0]), 'happy', 7000, true); }
// ---- screens ------------------------------------------------------------------
let VIEW = null, CUR = null;
function go(hash) { if (location.hash === '#' + hash) route(); else location.hash = hash; }
window.go = go;
function route() {
  let h = (location.hash || '').slice(1);
  if (h.startsWith('chat/')) { const c = DB.chats[h.slice(5)]; if (c) { CUR = c; h = 'chat'; } else h = 'home'; }
  if (!['welcome', 'home', 'chats', 'chat', 'map', 'gear'].includes(h)) h = 'home';
  const changed = VIEW !== h; VIEW = h;
  document.body.classList.toggle('on-home', h === 'home');   // 12-02: one Scout on home (the big one)
  document.body.dataset.view = h; closeDrawer();
  // a tip belongs to the screen it was said on: clear it when the screen changes
  if (changed || (h === 'chat' && innerWidth < 1200)) { $('#clip-b').hidden = true; $('#clippy').classList.remove('talking'); clearTimeout(clip.h); }
  for (const v of document.querySelectorAll('main.view')) {
    const on = v.id === 'v-' + h; v.hidden = !on;
    if (on && changed) { v.classList.remove('enter'); void v.offsetWidth; v.classList.add('enter'); }
  }
  const tab = h === 'chat' ? 'chats' : h;
  for (const b of document.querySelectorAll('nav.tabs button')) b.setAttribute('aria-selected', String(b.dataset.tab === tab));
  $('nav.tabs').style.display = h === 'welcome' ? 'none' : '';
  $('footer.composer').style.display = (h === 'home' || h === 'chat') ? '' : 'none';
  $('#clippy').classList.toggle('low', !(h === 'home' || h === 'chat'));
  $('#clippy').style.display = h === 'welcome' ? 'none' : '';
  $('#prompt').placeholder = h === 'chat' ? 'Message Scout' : 'Tell Scout what you want to do today';
  grow();
  if (changed || h === 'chat') window.scrollTo(0, h === 'chat' ? document.body.scrollHeight : 0);
  if (h === 'home') { paintHome(); if (changed) setTimeout(() => heroFrame(2, 1100), 350); } if (h === 'chats') paintChats(); if (h === 'chat') { paintChatHead(); render(true); } paintStop();
  if (h === 'welcome') paintWelcome(); paintMap(); paintGear(); paintStrip();
}
window.addEventListener('hashchange', route);
// ---- home ---------------------------------------------------------------------
function paintHome() {
  const box = $('#homebox'); if (!box || VIEW !== 'home') return;
  // 12-02 (Butch: "clean up home page a bit visually too, we do have that sidebar"): projects and
  // chats live in the ☰ sidebar; home is Scout, the crew model and the box
  box.innerHTML = '';
  // 12-03 (Fastlane: 9 visitors, 1 contributor): anyone who skipped Contribute on the welcome screen
  // gets a second, visible chance here; it goes away the moment the device starts helping
  const jb = $('#homejoinbox'); if (jb) jb.innerHTML = '';
  if (jb && !WK.started && token() && !(ST && ST.me && ST.me.host)) {
    const c = el('div', 'homejoin', jb);
    el('div', 'hj-t', c, 'Lend this device to the crew while the page is open. That’s what makes the big model work for everyone.');
    const b = el('button', 'btn green', c, 'Contribute this device'); b.type = 'button'; b.id = 'home-join';
    b.onclick = () => window.startHelping();
  }
  if (chatsSorted().length || Object.keys(DB.projects).length) {
    const hint = el('button', 'link homehint', box, 'Your chats and projects are in the ☰ menu');
    hint.type = 'button'; hint.onclick = () => openDrawer();
  }
}
function projRow(parent, p) {
// 11-28 (Butch: "projects needs the same swipe... as the chats have and 3 dots"): the same
  // iOS-style row as a chat: swipe left (or tap ⋯) for New chat / Edit / Delete
  const it = el('div', 'item swipe projrow', parent); it.style.flex = '1';
  const tray = el('div', 'tray', it);
  const nb = el('button', 't-move', tray, '+ Chat'); nb.type = 'button'; nb.onclick = () => go('chat/' + newChat(p.id).id);
  const eb = el('button', 't-ren', tray, 'Edit'); eb.type = 'button'; eb.onclick = () => { EDIT = { kind: 'edit-proj', id: p.id }; paintChats(); };
  const db = el('button', 't-del', tray, 'Delete'); db.type = 'button'; db.onclick = () => deleteProject(p.id);
  for (const b of tray.children) b.tabIndex = -1;
  const face = el('div', 'face', it);
  const o = el('button', 'open', face); el('b', '', o, '📁 ' + p.name);
  const bits = [];
  const n = chatsSorted(p.id).length; bits.push(`${n} chat${n === 1 ? '' : 's'}`);
  if (p.note) bits.push('has notes for the crew');
  if ((p.memory || []).length) bits.push(`remembers ${p.memory.length} thing${p.memory.length === 1 ? '' : 's'}`);
  el('span', 'note', o, bits.join(' · '));
  o.onclick = () => { if (it.classList.contains('opened')) { closeSwipes(); return; } go('chat/' + newChat(p.id).id); };
  const more = el('button', 'more', face, '⋯'); more.type = 'button'; more.setAttribute('aria-label', 'Options for ' + p.name);
  more.setAttribute('aria-expanded', 'false');
  more.onclick = () => { const was = it.classList.contains('opened'); closeSwipes(); if (!was) openSwipe(it); };
  wireSwipe(it, face);
  return it;
}
// ---- chats + projects ------------------------------------------------------------
let OPENPROJ = null, EDIT = null;   // EDIT = {kind, id} for an inline rename / confirm
function chatItem(parent, c, actions) {
  const it = el('div', 'item', parent); it.dataset.chat = c.id;
  if (EDIT && EDIT.kind === 'rename-chat' && EDIT.id === c.id) {
    const f = el('form', 'row', it); f.style.flex = '1';
    const inp = el('input', '', f); inp.value = c.title; inp.setAttribute('aria-label', 'Chat name'); inp.style.flex = '1';
    el('button', 'btn small', f, 'Save').type = 'submit';
    f.onsubmit = (ev) => { ev.preventDefault(); c.title = inp.value.trim().slice(0, 60) || c.title; EDIT = null; save(); repaintLists(); paintChatHead(); };
    setTimeout(() => inp.focus(), 0); return it;
  }
  if (EDIT && EDIT.kind === 'move-chat' && EDIT.id === c.id) {
    const box = el('div', 'movebox', it);
    el('b', '', box, 'Move “' + c.title + '” to');
    const ch = el('div', 'chips', box);
    const pick = (pid) => { c.project = pid; EDIT = null; save(); repaintLists(); };
    const none = el('button', 'chip' + (!c.project ? ' picked' : ''), ch, 'No project'); none.type = 'button'; none.onclick = () => pick(null);
    for (const p of Object.values(DB.projects)) { const b = el('button', 'chip' + (c.project === p.id ? ' picked' : ''), ch, '📁 ' + p.name); b.type = 'button'; b.onclick = () => pick(p.id); }
    const np = el('button', 'chip', ch, '+ New project'); np.type = 'button'; np.onclick = () => { EDIT = { kind: 'new-proj', moving: c.id }; OPENPROJ = null; if (VIEW !== 'chats') go('chats'); else paintChats(); };
    const x = el('button', 'chip', ch, 'Cancel'); x.type = 'button'; x.onclick = () => { EDIT = null; repaintLists(); };
    return it;
  }
  // iOS-style row: swipe left (or tap ⋯) to show Move / Rename / Delete behind it
  it.classList.add('swipe');
  const tray = el('div', 'tray', it);
  const mv = el('button', 't-move', tray, 'Move'); mv.type = 'button'; mv.onclick = () => { EDIT = { kind: 'move-chat', id: c.id }; repaintLists(); };
  const rn = el('button', 't-ren', tray, 'Rename'); rn.type = 'button'; rn.onclick = () => { EDIT = { kind: 'rename-chat', id: c.id }; repaintLists(); };
  const dl = el('button', 't-del', tray, 'Delete'); dl.type = 'button'; dl.onclick = () => deleteChat(c.id);
  for (const b of tray.children) b.tabIndex = -1;
  const face = el('div', 'face', it);
  const o = el('button', 'open', face); el('b', '', o, c.title);
  const live = c.msgs.some((m) => m.kind === 'crew' && (m.status === 'queued' || m.status === 'processing'));
  el('span', 'note', o, (live ? '🏕 crew working · ' : '') + ago(c.updated) + (c.project && DB.projects[c.project] && !actions ? ' · 📁 ' + DB.projects[c.project].name : ''));
  o.onclick = () => { if (it.classList.contains('opened')) { closeSwipes(); return; } go('chat/' + c.id); };
  const more = el('button', 'more', face, '⋯'); more.type = 'button'; more.setAttribute('aria-label', 'Options for ' + c.title);
  more.setAttribute('aria-expanded', 'false');
  more.onclick = () => { const was = it.classList.contains('opened'); closeSwipes(); if (!was) openSwipe(it); };
  wireSwipe(it, face);
  return it;
}
function repaintLists() { if (VIEW === 'chats') paintChats(); else if (VIEW === 'home') paintHome(); }
function openSwipe(it) {
  it.classList.add('opened'); const w = it.querySelector('.tray').offsetWidth;
  it.querySelector('.face').style.transform = `translateX(${-w}px)`;
  for (const b of it.querySelectorAll('.tray button')) b.tabIndex = 0;
  const m = it.querySelector('.more'); if (m) m.setAttribute('aria-expanded', 'true');
}
function closeSwipes(except) {
  for (const it of document.querySelectorAll('.item.swipe.opened')) {
    if (it === except) continue;
    it.classList.remove('opened'); it.querySelector('.face').style.transform = '';
    for (const b of it.querySelectorAll('.tray button')) b.tabIndex = -1;
    const m = it.querySelector('.more'); if (m) m.setAttribute('aria-expanded', 'false');
  }
}
function wireSwipe(it, face) {
  let x0 = 0, y0 = 0, dx = 0, mode = '', base = 0;
  face.addEventListener('touchstart', (e) => {
    const t = e.touches[0]; x0 = t.clientX; y0 = t.clientY; dx = 0; mode = '';
    base = it.classList.contains('opened') ? -it.querySelector('.tray').offsetWidth : 0;
  }, { passive: true });
  face.addEventListener('touchmove', (e) => {
    const t = e.touches[0], mx = t.clientX - x0, my = t.clientY - y0;
    if (!mode) { if (Math.abs(mx) < 8 && Math.abs(my) < 8) return; mode = Math.abs(mx) > Math.abs(my) ? 'x' : 'y'; if (mode === 'x') { closeSwipes(it); face.style.transition = 'none'; } }
    if (mode !== 'x') return;
    e.preventDefault();
    const w = it.querySelector('.tray').offsetWidth;
    dx = Math.max(-w - 30, Math.min(0, base + mx));
    face.style.transform = `translateX(${dx}px)`;
  }, { passive: false });
  face.addEventListener('touchend', () => {
    if (mode !== 'x') return;
    face.style.transition = '';
    const w = it.querySelector('.tray').offsetWidth;
    if (dx < -w * 0.4) openSwipe(it); else { it.classList.remove('opened'); face.style.transform = ''; closeSwipes(); }
    // a swipe is not a tap: swallow the click that follows it
    const stop = (ev) => { ev.stopPropagation(); ev.preventDefault(); };
    face.addEventListener('click', stop, { capture: true, once: true }); setTimeout(() => face.removeEventListener('click', stop, { capture: true }), 350);
  });
}
document.addEventListener('touchstart', (e) => { if (!e.target.closest('.item.swipe')) closeSwipes(); }, { passive: true });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeSwipes(); });
// delete at once, with a few seconds to undo (like iOS)
let UNDO = null;
function deleteChat(id) {
  const c = DB.chats[id]; if (!c) return;
  if (UNDO) clearTimeout(UNDO.h);
  delete DB.chats[id]; save(); EDIT = null;
  if (CUR && CUR.id === id) { CUR = null; go('chats'); } else repaintLists();
  const bar = $('#undo'); bar.querySelector('span').textContent = 'Chat deleted';
  const t = $('#toast'), tb = t.style.display === 'flex' ? t.getBoundingClientRect().bottom : 0;   // below a showing toast
  bar.style.top = Math.max(8, document.querySelector('header.top').getBoundingClientRect().bottom + 10, tb + 8) + 'px';
  bar.hidden = false;
  UNDO = { c, h: setTimeout(hideUndo, 4000) };
}
// a project goes the same way (its chats stay, outside any project), undo puts it all back
function deleteProject(id) {
  const p = DB.projects[id]; if (!p) return;
  if (UNDO) clearTimeout(UNDO.h);
  const moved = chatsSorted(id).map((c) => c.id);
  for (const cid of moved) DB.chats[cid].project = null;
  delete DB.projects[id]; save(); EDIT = null; repaintLists();
  const bar = $('#undo'); bar.querySelector('span').textContent = 'Project deleted (its chats stay)';
  bar.style.top = Math.max(8, document.querySelector('header.top').getBoundingClientRect().bottom + 10) + 'px';
  bar.hidden = false;
  UNDO = { p, moved, h: setTimeout(hideUndo, 4000) };
}
function hideUndo() { if (UNDO) clearTimeout(UNDO.h); UNDO = null; $('#undo').hidden = true; }
// any tap anywhere else puts it away (iOS-style)
document.addEventListener('pointerdown', (e) => { if (UNDO && !e.target.closest('#undo')) setTimeout(hideUndo, 0); }, true);
function undoDelete() {
  if (!UNDO) return; clearTimeout(UNDO.h);
  if (UNDO.p) { DB.projects[UNDO.p.id] = UNDO.p; for (const cid of UNDO.moved) if (DB.chats[cid]) DB.chats[cid].project = UNDO.p.id; }
  else DB.chats[UNDO.c.id] = UNDO.c;
  save(); UNDO = null; $('#undo').hidden = true; repaintLists();
}
window.undoDelete = undoDelete;
function startNewProject() { EDIT = { kind: 'new-proj' }; paintChats(); }
window.startNewProject = startNewProject;
// ---- sidebar (Butch 11-24: projects + older chats in a side menu like ChatGPT; on phones the
// chat box covered the list) ----
function paintDrawer() {
  const box = $('#drawerbox'); if (!box) return;
  box.innerHTML = '';
  const projs = Object.values(DB.projects).sort((a, b) => b.created - a.created);
  if (projs.length) {
    el('div', 'dsec', box, 'Projects');
    for (const p of projs) {
      const b = el('button', 'ditem proj', box, '📁 ' + p.name); b.type = 'button';
      b.onclick = () => { OPENPROJ = p.id; go('chats'); };
      for (const c of chatsSorted(p.id).slice(0, 4)) {
        const cb = el('button', 'ditem sub' + (CUR && CUR.id === c.id ? ' on' : ''), box, c.title || 'New chat'); cb.type = 'button';
        cb.onclick = () => go('chat/' + c.id);
      }
    }
  }
  const loose = chatsSorted().filter((c) => !c.project);
  el('div', 'dsec', box, loose.length ? 'Chats' : 'No chats yet');
  for (const c of loose.slice(0, 60)) {
    const b = el('button', 'ditem' + (CUR && CUR.id === c.id ? ' on' : ''), box, c.title || 'New chat'); b.type = 'button';
    el('span', 'when', b, ago(c.updated));
    b.onclick = () => go('chat/' + c.id);
  }
}
function openDrawer() {
  paintDrawer();
  $('#drawer').hidden = false; $('#drawer-back').hidden = false;
  requestAnimationFrame(() => document.body.classList.add('drawer-open'));
  $('#menu-btn').setAttribute('aria-expanded', 'true');
}
function closeDrawer() {
  const d = $('#drawer'); if (!d || d.hidden) return;
  document.body.classList.remove('drawer-open');
  $('#menu-btn').setAttribute('aria-expanded', 'false');
  setTimeout(() => { if (!document.body.classList.contains('drawer-open')) { d.hidden = true; $('#drawer-back').hidden = true; } }, 220);
}
window.openDrawer = openDrawer; window.closeDrawer = closeDrawer;
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });
function paintChats() {
  const box = $('#chatsbox'); if (!box || VIEW !== 'chats') return;
  box.innerHTML = '';
  const top = el('div', 'row', box);
  const nc = el('button', 'btn', top, '+ New chat'); nc.id = 'chats-newchat'; nc.onclick = () => go('chat/' + newChat().id);
  const np = el('button', 'btn alt', top, '+ New project'); np.id = 'chats-newproj'; np.onclick = startNewProject;
  if (EDIT && EDIT.kind === 'new-proj') {
    const f = el('form', 'card proj', box);
    el('b', '', f, 'New project');
    const inp = el('input', '', f); inp.placeholder = 'Project name (e.g. Garden plans)'; inp.setAttribute('aria-label', 'Project name');
    inp.style.cssText = 'display:block;width:100%;margin:8px 0';
    const note = el('textarea', '', f); note.placeholder = 'Optional notes Scout passes to the crew (e.g. “we live in South Carolina, two kids”)';
    note.setAttribute('aria-label', 'Project notes'); note.style.cssText = 'display:block;width:100%;min-height:60px;margin-bottom:8px';
    const r = el('div', 'row', f); el('button', 'btn small', r, 'Create project').type = 'submit';
    const x = el('button', 'btn alt small', r, 'Cancel'); x.type = 'button'; x.onclick = () => { EDIT = null; paintChats(); };
    f.onsubmit = (ev) => { ev.preventDefault(); const name = inp.value.trim(); if (!name) { inp.focus(); return; }
      const p = { id: uid(), name: name.slice(0, 40), note: note.value.trim().slice(0, 600), created: Date.now() }; DB.projects[p.id] = p; if (EDIT && EDIT.moving && DB.chats[EDIT.moving]) DB.chats[EDIT.moving].project = p.id; OPENPROJ = p.id; EDIT = null; save(); paintChats(); };
    setTimeout(() => inp.focus(), 0);
  }
  for (const p of Object.values(DB.projects).sort((a, b) => b.created - a.created)) {
    const sec = el('section', 'proj', box); sec.dataset.proj = p.id;
    const head = el('div', 'head', sec);
    if (EDIT && EDIT.kind === 'edit-proj' && EDIT.id === p.id) {
      const f = el('form', 'card', sec); f.style.width = '100%';
      const inp = el('input', '', f); inp.value = p.name; inp.setAttribute('aria-label', 'Project name'); inp.style.cssText = 'display:block;width:100%;margin-bottom:8px';
      const note = el('textarea', '', f); note.value = p.note || ''; note.setAttribute('aria-label', 'Project notes'); note.placeholder = 'Notes Scout passes to the crew';
      note.style.cssText = 'display:block;width:100%;min-height:60px;margin-bottom:8px';
      const mb = el('div', 'memlist', f), mem = p.memory || [];
      el('b', '', mb, 'Project memory');
      el('div', 'note', mb, mem.length ? 'Scout adds a line after each crew answer here. New chats in this project start with these and your notes.'
                                       : 'Empty so far. After a crew answer in this project, Scout notes what was decided here, and new chats start with it.');
      mem.forEach((x, i) => { const row = el('div', 'memrow', mb); el('span', '', row, x.text);
        const del = el('button', 'link', row, 'remove'); del.type = 'button'; del.setAttribute('aria-label', 'Remove: ' + x.text);
        del.onclick = () => { p.note = note.value.trim().slice(0, 600); p.memory.splice(i, 1); save(); paintChats(); }; });
      const r = el('div', 'row', f); el('button', 'btn small', r, 'Save').type = 'submit';
      const del = el('button', 'btn alt small', r, 'Delete project'); del.type = 'button';
      del.onclick = () => { EDIT = { kind: 'del-proj', id: p.id }; paintChats(); };
      f.onsubmit = (ev) => { ev.preventDefault(); p.name = inp.value.trim().slice(0, 40) || p.name; p.note = note.value.trim().slice(0, 600); EDIT = null; save(); paintChats(); };
      sec.removeChild(head); sec.prepend(f); continue;
    }
    projRow(head, p);
    const list = el('div', 'list', sec);
    const cs = chatsSorted(p.id);
    if (!cs.length) el('div', 'empty', list, 'No chats in this project yet.');
    for (const c of cs) chatItem(list, c, true);
    if (OPENPROJ === p.id) { setTimeout(() => sec.scrollIntoView({ block: 'start' }), 0); OPENPROJ = null; }
  }
  el('h2', 'sec', box, Object.keys(DB.projects).length ? 'Other chats' : 'Chats');
  const list = el('div', 'list', box);
  const loose = chatsSorted(null);
  if (!loose.length) el('div', 'empty', list, 'Nothing here yet.');
  for (const c of loose) chatItem(list, c, true);
}
// ---- one chat -----------------------------------------------------------------------
function paintChatHead() {
  if (!CUR) return;
  $('#chat-title').textContent = CUR.title;
  const p = CUR.project && DB.projects[CUR.project];
  $('#chat-proj').textContent = p ? '📁 ' + p.name : '';
  $('#chat-proj').style.display = p ? '' : 'none';
}
function crewTrack(m) {
  const s = m.status, live = s === 'queued' || s === 'processing';
  const stage = s === 'ready' ? 4 : s === 'processing' ? 3 : s === 'queued' ? 2 : 1;
  if (s === 'waiting') return [['Prompt built', 'done'], ['Your device joins', 'now'], ['In line', ''], ['Crew working', ''], ['Answer ready', '']];
  return [['Prompt built', 1], [m.queue_position ? `In line (#${m.queue_position})` : 'In line', 2], ['Crew working', 3], ['Answer ready', 4]]
    .map(([t, i]) => [t, i < stage || (i === 4 && s === 'ready') ? 'done' : i === stage && live ? 'now' : '']);
}
const niceModel = (s) => String(s).replace(/-A\d+B.*$/, '').replace(/^Qwen3-/, 'Qwen3 ');
function crewText(m) {
  if (m.status === 'waiting') return 'Waiting for your device to finish joining, then it goes';
  const age = (Date.now() - (m.t0 || 0)) / 1000, live = m.status === 'queued' || m.status === 'processing';
  if (live && age < 2.5) return 'Firing up the crew!';
  if (m.status === 'queued') return 'Waiting for a free crew' + (m.queue_position ? ` (#${m.queue_position} in line)` : '');
  if (m.status === 'processing' && ST && ST.crew && ST.crew.recovering) return 'A device dropped, so the crew is reloading its part. Your answer picks up where it left off.';
  if (m.status === 'processing') return m.progress || 'The crew is working on it…';
  if (m.status === 'ready') return 'The crew figured it out!';
  if (m.status === 'failed') return 'The trail got bumpy.';
  if (m.status === 'cancelled') return 'Called off.';
  return m.status || '';
}
const nodes = new Map();
function botShell(m, pose) {
  const p = { el: el('div', 'msg bot') };
  p.av = el('div', 'av', p.el); p.img = el('img', 'fox', p.av); p.img.alt = 'Scout the fox'; p.img.src = fox(pose);
  p.col = el('div', 'col', p.el);
  return p;
}
function setPose(p, pose) { if (p.pose !== pose) { p.pose = pose; p.img.src = fox(pose); p.img.alt = 'Scout the fox, ' + pose; } }
const show = (e, on) => { e.style.display = on ? '' : 'none'; };
const BUILD = {
  // 12-02 (Butch: "prompts be able to be edited, either after scout or crew responds.. or if you
  // stop either mid reply"): Edit shows once nothing after this message is still answering
  user(m) {
    const p = { el: el('div', 'msg user') };
    let shown = null, editing = false;
    p.up = () => {
      if (editing) return;
      const can = canEdit(CUR, m), key = m.content + '|' + can;
      if (shown === key) return; shown = key;
      p.el.classList.remove('editing'); p.el.innerHTML = '';
      el('span', 'txt', p.el, m.content);
      if (!can) return;
      const b = el('button', 'edit-msg', p.el, 'Edit'); b.type = 'button'; b.setAttribute('aria-label', 'Edit this message');
      b.onclick = () => {
        editing = true; p.el.classList.add('editing'); p.el.innerHTML = '';
        const ta = el('textarea', '', p.el); ta.value = m.content; ta.setAttribute('aria-label', 'Edit your message');
        const later = CUR.msgs.indexOf(m) < CUR.msgs.length - 1;
        if (later) el('div', 'edit-note', p.el, 'Sending replaces this message and everything after it.');
        const row = el('div', 'edit-row', p.el);
        const cx = el('button', 'btn alt small', row, 'Cancel'); cx.type = 'button';
        const ok = el('button', 'btn small', row, 'Send'); ok.type = 'button';
        const done = () => { editing = false; shown = null; p.up(); };
        cx.onclick = done;
        ok.onclick = () => { const t = ta.value.trim(); if (!t) return ta.focus(); editing = false; editResend(CUR, m, t); };
        ta.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ok.click(); } else if (e.key === 'Escape') done(); });
        ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length);
      };
    };
    return p;
  },
  fox(m) {   // Scout talking: a word bubble, maybe a question with choices
    const p = botShell(m, m.pose || 'front');
    p.say = el('div', 'say', p.col);
    p.up = () => {
      setPose(p, m.pose || 'front');
      p.say.innerHTML = '';
      if (m.step) el('div', 'step', p.say, m.step);
      if (m.pending) { const b = el('div', 'building', p.say); el('span', '', b, m.text); el('span', 'dots', b).innerHTML = '<i></i><i></i><i></i>'; return; }
      el('div', 'body', p.say, m.text);
      if (m.sub) el('div', 'sub', p.say, m.sub);
      if (m.file) { const fb = el('button', 'btn small', p.say, '⬇ Download ' + m.file.name); fb.type = 'button'; fb.style.marginTop = '10px';
                    fb.onclick = () => saveFile(m.file.name, m.file.text, m.file.mime || 'text/plain'); }
      if (m.action === 'join' && !(ST && ST.me && ST.me.eligible)) { const b = el('button', 'btn green small', p.say, 'Join the crew'); b.style.marginTop = '8px'; b.onclick = () => go('welcome'); }
    };
    return p;
  },
  brief(m) {   // the brief Scout built; editable until it's sent
    if (m.auto) { const p = { el: el('div', '') }; p.el.hidden = true; p.up = () => {}; return p; }   // 12-01: just the question again; not shown
    const p = botShell(m, 'clever');
    const card = el('div', 'brief', p.col);
    el('h3', '', card, m.sent ? 'The brief the crew got' : 'The brief for the crew');
    p.ta = el('textarea', '', card); p.ta.setAttribute('aria-label', 'Brief for the crew');
    p.ta.oninput = () => { m.text = p.ta.value; save(); };
    p.row = el('div', 'row', card); p.row.style.marginTop = '8px';
    const send = el('button', 'btn green', p.row, 'Send to the crew'); send.dataset.act = 'send-brief'; send.onclick = () => sendBrief(m);
    const over = el('button', 'btn alt small', p.row, 'Start over'); over.dataset.act = 'start-over'; over.onclick = () => startOver(m);
    p.up = () => {
      if (p.ta.value !== m.text && document.activeElement !== p.ta) p.ta.value = m.text;
      p.ta.readOnly = !!m.sent; show(p.row, !m.sent);
      if (!p.sized) { p.sized = true; requestAnimationFrame(() => { p.ta.style.height = 'auto'; p.ta.style.height = Math.min(320, p.ta.scrollHeight + 6) + 'px'; }); }
      card.querySelector('h3').textContent = m.sent ? 'The brief the crew got' : 'The brief for the crew';
      if (m.sent) { p.ta.style.height = 'auto'; p.ta.style.height = p.ta.scrollHeight + 'px'; }
    };
    return p;
  },
  scout(m) {   // Scout's own answer (a job on Scout's model)
    const p = botShell(m, 'thinking');
    p.who = el('div', 'who', p.col);
    p.say = el('div', 'say', p.col);
    p.think = el('div', 'building', p.say); p.think.innerHTML = 'Scout’s thinking <span class="dots"><i></i><i></i><i></i></span>';
    p.body = el('div', 'body', p.say);
    p.note = el('div', 'note', p.col);
    p.err = el('div', 'note', p.col);
    p.acts = el('div', 'row', p.col); p.acts.style.marginTop = '6px';
    p.retry = el('button', 'btn alt small retry', p.acts, 'Try again'); p.retry.onclick = () => retry(m);
    p.crew = el('button', 'link', p.acts, 'Ask the crew instead'); p.crew.dataset.act = 'ask-crew'; p.crew.onclick = () => askCrewInstead(m);
    p.exp = exportBar(p.col, m);
    p.up = () => {
      p.exp();
      const live = m.status === 'queued' || m.status === 'processing';
      setPose(p, m.status === 'failed' ? 'surprised' : live && !m.content ? 'thinking' : 'happy');
      // 11-29 (Butch, iPhone: "says Scout thinking... using the 30B model"): phones' quick questions
      // are answered by the crew; say so, and say when it's waiting for the crew to get ready
      const byCrew = !!m.model && !/1\.7B|on this device/.test(m.model);
      p.who.textContent = (byCrew ? 'The crew' : 'Scout') + (m.model ? ' · ' + m.model : '');
      p.think.firstChild.textContent = m.progress ? m.progress + ' ' : byCrew ? 'The crew is answering ' : 'Scout’s thinking ';
      show(p.think, live && !m.content);
      renderBody(p.body, m.content, live);
      show(p.body, !!m.content);
      p.note.textContent = m.note || ''; show(p.note, m.status === 'ready' && !!m.note);
      p.err.textContent = m.status === 'failed' ? 'The trail got bumpy. ' + (m.error || '') : ''; show(p.err, m.status === 'failed');
      show(p.retry, m.status === 'failed');
      // 11-29 (Butch, iPhone): no "ask the crew instead" when the crew already answered
      show(p.crew, m.status === 'ready' && !byCrew && !!(ST && ST.me && ST.me.eligible && ST.crew && ST.crew.available) && !m.escalated);
    };
    return p;
  },
  crew(m) {   // a crew job: the queue, explained
    const p = botShell(m, 'calling');
    p.who = el('div', 'who', p.col);
    p.card = el('div', 'crew', p.col);
    p.band = el('div', 'band', p.card); p.st = el('span', 'st', p.band);
    p.dots = el('span', 'dots', p.band); p.dots.innerHTML = '<i></i><i></i><i></i>';
    // 12-02: first run on a device: how far the kit download is
    p.kitbar = el('div', 'kitbar', p.card); p.kitfill = el('i', '', p.kitbar);
    el('span', 'spacer', p.band);
    p.bell = el('button', 'btn alt small', p.band, '🔔 Ping me'); p.bell.dataset.act = 'ping';
    p.bell.onclick = () => askPing(m);
    // 12-01 (Butch: "call off isn't needed with the stop button below")
    // 12-01 (Butch: "the whole screen is full of this nonsense"): the status line and the answer;
    // no step pills, no explanations
    p.inner = el('div', 'inner', p.card);
    p.body = el('div', 'body', p.inner);
    p.err = el('div', 'note', p.inner);
    p.retry = el('button', 'btn alt small retry', p.col, 'Try again'); p.retry.style.marginTop = '6px'; p.retry.onclick = () => retry(m);
    // 12-02 (Butch: "change a detail" was confusing next to a follow-up and editing the message): gone
    p.exp = exportBar(p.col, m);
    p.up = () => {
      p.exp();
      const live = m.status === 'queued' || m.status === 'processing';
      const age = Date.now() - (m.t0 || 0);
      setPose(p, m.status === 'failed' ? 'surprised' : live && age < 2500 ? 'calling' : live ? 'map' : m.status === 'ready' ? 'complete' : 'clever');
      p.who.textContent = 'The crew' + (m.model ? ' · ' + niceModel(m.model) : '');
      p.band.className = 'band ' + (m.status || ''); p.st.textContent = crewText(m);
      show(p.kitbar, live && m.kit_pct != null); if (m.kit_pct != null) p.kitfill.style.width = Math.max(3, m.kit_pct) + '%';
      show(p.dots, live || m.status === 'waiting');
      show(p.bell, live && 'Notification' in window && !m.ping);
      renderBody(p.body, m.content, live);
      show(p.body, !!m.content); show(p.inner, !!m.content || m.status === 'failed');
      p.err.textContent = m.status === 'failed' ? (m.error || '') : ''; show(p.err, m.status === 'failed');
      show(p.retry, m.status === 'failed');
    };
    return p;
  },
};
function stampOf(at) {
  const d = new Date(at), now = new Date();
  const time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  if (d.toDateString() === now.toDateString()) return time;
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return 'Yesterday ' + time;
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' }) + ' ' + time;
}
// swipe left to see the times; let go and they slide away
(function swipeTimes() {
  let x0 = 0, y0 = 0, on = false, wheelT = 0;
  const th = () => $('#thread');
  const set = (dx) => { const t = th(); if (t) t.style.transform = dx ? `translateX(${Math.max(-76, Math.min(0, dx))}px)` : ''; };
  document.addEventListener('touchstart', (e) => { if (!e.target.closest || !e.target.closest('#thread')) return; x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; on = false; }, { passive: true });
  document.addEventListener('touchmove', (e) => {
    if (!e.target.closest || !e.target.closest('#thread')) return;
    const dx = e.touches[0].clientX - x0, dy = e.touches[0].clientY - y0;
    if (!on && dx < -12 && Math.abs(dx) > Math.abs(dy) * 1.5) { on = true; th().classList.add('peeking'); }
    if (on) set(dx);
  }, { passive: true });
  document.addEventListener('touchend', () => { if (!on) return; on = false; const t = th(); if (t) t.classList.remove('peeking'); set(0); }, { passive: true });
  document.addEventListener('wheel', (e) => {
    if (!e.target.closest || !e.target.closest('#thread') || Math.abs(e.deltaX) < Math.abs(e.deltaY) || e.deltaX <= 2) return;
    set(-76); clearTimeout(wheelT); wheelT = setTimeout(() => set(0), 1500);
  }, { passive: true });
})();
function render(scroll) {
  const th = $('#thread'); if (!th || !CUR) return;
  const keep = new Set();
  if (th.dataset.chat !== CUR.id) { th.innerHTML = ''; th.dataset.chat = CUR.id; nodes.clear(); }
  $('#chat-empty').style.display = CUR.msgs.length ? 'none' : '';
  CUR.msgs.forEach((m, i) => {
    if (!m.key) m.key = uid();
    keep.add(m.key);
    let p = nodes.get(m.key);
    if (!p) { p = (BUILD[m.kind] || BUILD.fox)(m); if (render.ready) p.el.classList.add('new'); nodes.set(m.key, p); }
    if (th.children[i] !== p.el) th.insertBefore(p.el, th.children[i] || null);
    p.up();
    const at = m.doneAt || m.at || m.t0; if (at && !p.el.hidden) { const t = stampOf(at); if (p.el.dataset.time !== t) p.el.dataset.time = t; }
  });
  for (const [k, p] of nodes) if (!keep.has(k)) { p.el.remove(); nodes.delete(k); }
  render.ready = true;
  if (scroll) window.scrollTo(0, document.body.scrollHeight);
}
function pushMsg(c, m) { m.key = uid(); if (!m.at) m.at = Date.now(); c.msgs.push(m); touch(c); if (CUR === c && VIEW === 'chat') render(true); return m; }
function upd(c) { save(); if (CUR === c && VIEW === 'chat') render(); paintStop(); }
// Stop (Butch 11-21): a circle with a square, beside Send, while Scout or the crew is
// answering in this chat. Send stays: you can keep chatting while the crew works.
function liveAnswer(c) {
  if (!c) return null;
  return [...c.msgs].reverse().find((m) => (m.kind === 'scout' || m.kind === 'crew') &&
    (m.status === 'queued' || m.status === 'processing' || m.status === 'waiting')) || null;
}
// 12-02: a message can be edited when no answer after it is still running (finished or stopped)
function canEdit(c, m) {
  if (!c) return false;
  const i = c.msgs.indexOf(m); if (i < 0) return false;
  return !c.msgs.slice(i + 1).some((x) => ((x.kind === 'scout' || x.kind === 'crew') &&
    (x.status === 'queued' || x.status === 'processing' || x.status === 'waiting')) || (x.kind === 'fox' && x.pending));
}
// the edited message and everything after it go; the new words are asked again the same way
function editResend(c, m, text) {
  const i = c.msgs.indexOf(m); if (i < 0) return;
  const next = c.msgs[i + 1];
  let changeOf = null;                          // it was a change to a finished Deep Brief: stay a change
  if (next && next.kind === 'crew' && next.revOf) { const src = c.msgs.find((x) => x.job === next.revOf); if (src && c.msgs.indexOf(src) < i) changeOf = src.key; }
  for (const x of c.msgs.slice(i)) if (x.stop) { try { x.stop(); } catch (e) {} }
  c.msgs.splice(i);
  c.change = changeOf;
  if (i === 0) c.title = 'New chat';
  touch(c); upd(c); render(true);
  send(text);
}
function paintStop() { const b = $('#stop-btn'); if (b) b.hidden = !(VIEW === 'chat' && liveAnswer(CUR)); }
window.stopAnswer = () => {
  const m = liveAnswer(CUR); if (!m) return;
  if (m.stop) m.stop();                                        // Scout on this device
  else if (m.status === 'waiting') { m.status = 'cancelled'; } // never sent
  else if (m.job) fetch('/jobs/' + m.job + '/cancel', { method: 'POST' }).catch(() => {});
  clip(m.kind === 'crew' ? 'Called off. The crew moves on to the next job.' : 'Stopped.', 'front', 3500);
  upd(CUR);
};
// ---- jobs ---------------------------------------------------------------------------
function toast(text, c, m) {
  const t = $('#toast');
  t.innerHTML = `<img src="${fox('complete')}" alt="">` + esc(text); t.style.display = 'flex';
  t.style.top = Math.max(8, document.querySelector('header.top').getBoundingClientRect().bottom + 8) + 'px';
  t.onclick = () => { t.style.display = 'none'; go('chat/' + c.id); setTimeout(() => { const p = nodes.get(m.key); if (p) p.el.scrollIntoView({ behavior: 'smooth' }); }, 100); };
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.style.display = 'none'; }, 6500);
}
const baseTitle = document.title;
document.addEventListener('visibilitychange', () => { if (!document.hidden) document.title = baseTitle; });
// The page restarting itself on purpose is not a crash: clear the "loading" marker first,
// or the host learns this device's limit from our own reload (11-22: a 25 s resume reload
// mid-load cut the PC from 41 layers to 2). A real browser kill still leaves the marker.
function selfReload() { try { localStorage.removeItem('qm_loading'); } catch (e) {} location.reload(); }
// Back on the tab during setup: drop the "paused" label at once, and if setup has
// not moved 25 s later, restart the page: a returning device rejoins by itself and
// keeps what it already proved (11-21: a PC's memory test hung after the tab was hidden)
document.addEventListener('visibilitychange', () => {
  if (document.hidden || !WK.started || isOnline()) return;
  if (WK.paused) { WK.paused = false; WK.now = 'Picking up where it left off…'; paintStrip(); paintWelcome(); }
  const mark = WK.lastAt || 0;
  clearTimeout(WK.resumeT);
  WK.resumeT = setTimeout(() => {
    if (!document.hidden && WK.started && !isOnline() && (WK.lastAt || 0) === mark) selfReload();
  }, 25000);
});
function announceReady(c, m) {
  // on that chat: Scout says it; anywhere else: a toast that takes you there
  const here = VIEW === 'chat' && CUR === c;
  toast(here ? 'Your crew answer is ready!' : `Crew answer ready: “${(c.title || 'your chat').slice(0, 32)}” · tap to open`, c, m);
  if (document.hidden) document.title = '● Answer ready · ' + baseTitle;
  if (m.ping && 'Notification' in window && Notification.permission === 'granted' && document.hidden) {
    try { new Notification('Your crew answer is ready', { body: c.title, icon: fox('complete') }); } catch (e) {}
  }
}
async function askPing(m) {
  try { const r = await Notification.requestPermission(); m.ping = r === 'granted'; } catch (e) { m.ping = false; }
  clip(m.ping ? 'I’ll ping you here when the answer is ready. Keep this tab open.' : 'No pings allowed in this browser, so I’ll show it here when it’s ready.', 'front');
  save(); render();
}
const POLLING = new Set();   // in memory only: a saved flag would block polling after a reload
async function poll(c, m) {
  if (POLLING.has(m.job)) return; POLLING.add(m.job);
  for (;;) {
    let j;
    try {
      const r = await fetch('/jobs/' + m.job, { cache: 'no-store' });
      if (r.status === 404) {
        // 11-26 (host switch): a new host doesn't have the old host's jobs; resend the same
        // request there instead of failing (twice at most)
        if (m.req && (m.resent || 0) < 2) {
          m.resent = (m.resent || 0) + 1; m.status = 'queued'; m.error = '';
          clip('The crew moved to another host. I resent your request there.', 'map');
          POLLING.delete(m.job); upd(c); submit(c, m, m.req.mode, m.req.messages, true); return;
        }
        m.status = 'failed'; m.error = 'The host restarted and lost this job.'; break;
      }
      j = await r.json();
    } catch (e) { await sleep(2000); continue; }
    const was = m.status, wasPos = m.queue_position;
    Object.assign(m, { status: j.status, content: j.text, model: j.model || m.model, error: j.error, queue_position: j.queue_position, progress: j.progress || '', kit_pct: j.kit_pct == null ? null : j.kit_pct });
    if (m.kind === 'crew' && j.status === 'processing' && was === 'queued') clip('Your spot came up! The crew is working on it now.', 'map');
    else if (m.kind === 'crew' && j.status === 'queued' && wasPos && j.queue_position < wasPos) clip(`Moving up: you’re #${j.queue_position} in line.`, 'map');
    upd(c); if (m.kind === 'scout' && CUR === c && VIEW === 'chat') window.scrollTo(0, document.body.scrollHeight);
    if (['ready', 'failed', 'cancelled'].includes(j.status)) {
      // 12-01 (Butch: "when the crew finally finishes an answer the time stamp should be updated to the finish time")
      if (!m.doneAt) m.doneAt = Date.now();
      if (m.kind === 'crew' && j.status === 'ready' && was !== 'ready') { announceReady(c, m); rememberAnswer(c, m); }
      if (m.kind === 'crew' && j.status === 'failed') clip('The crew hit a snag. Tap “Try again” and I’ll resend the same brief.', 'surprised');
      break;
    }
    await sleep(m.kind === 'crew' ? 900 : 300);
  }
  POLLING.delete(m.job); touch(c); upd(c);
}
function pastMsgs(c, upto) {   // what the models see: your words + finished answers
  return c.msgs.slice(0, upto).filter((m) => m.kind === 'user' || ((m.kind === 'scout' || m.kind === 'crew') && m.status === 'ready' && m.content))
    .map((m) => ({ role: m.kind === 'user' ? 'user' : 'assistant', content: m.content }));
}
// Scout's memory on a phone is 1,024 tokens, answer included (KV_CTX): it gets the
// newest part of the chat only, about 2,400 characters (~600 tokens), cutting long
// crew answers to their start. The crew still gets the whole chat.
const SCOUT_CHARS = 2400;
function scoutContext(messages, reserve = 0) {
  const out = []; let left = Math.max(600, SCOUT_CHARS - reserve);
  for (let i = messages.length - 1; i >= 0 && left > 0; i--) {
    const m = messages[i]; let t = m.content || '';
    if (t.length > left) t = i === messages.length - 1 ? t.slice(-left) : t.slice(0, Math.max(0, left - 1)) + '…';
    out.unshift({ role: m.role, content: t }); left -= t.length;
  }
  return out.length ? out : messages.slice(-1);
}
async function submit(c, m, mode, messages, prepared) {
  if (!prepared) {
    // project notes + memory lead the chat (a crew job built from a brief has them in the brief already)
    const pc = (mode === 'light' || !m.brief) ? projContext(c, mode === 'light' ? 600 : 1500) : '';
    if (mode === 'light') messages = scoutContext(messages, pc.length);
    if (pc) messages = [{ role: 'system', content: pc }].concat(messages);
    m.req = { mode, messages };            // kept so a host switch can resend it
  }
  for (let tries = 0; ; tries++) {
    try {
      const j = await post('/jobs', { mode, messages, conversation_id: c.id, context_version: c.version, max_tokens: mode === 'heavy' ? 600 : 900, split: mode === 'heavy' && !!m.brief && m.deep !== false, effort: m.effort || 'short' });
      Object.assign(m, { job: j.id, model: j.model, status: j.status, note: j.note || m.note, t0: Date.now(), queue_position: j.queue_position });
      upd(c); poll(c, m); return;
    } catch (e) {
      // the host is moving to another machine (or the new one is starting): wait and resend
      if (e.retry_s && tries < 15) { m.status = 'queued'; m.error = ''; upd(c); await sleep(e.retry_s * 1000); continue; }
      m.status = 'failed'; m.error = e.message; upd(c); return;
    }
  }
}
async function sendChange(c, m) {
  try {
    const j = await post('/jobs/' + m.revOf + '/revise', { change: m.change });
    Object.assign(m, { job: j.id, model: j.model, status: j.status, note: j.note || m.note, t0: Date.now(), queue_position: j.queue_position });
    upd(c); poll(c, m);
  } catch (e) { m.status = 'failed'; m.error = e.message; upd(c); }
}
function retry(m) {
  const c = CUR;
  Object.assign(m, { status: 'queued', content: '', error: '', t0: Date.now(), queue_position: null }); upd(c);
  if (m.kind === 'crew' && m.revOf) sendChange(c, m);
  else if (m.kind === 'crew') submit(c, m, 'heavy', m.messages);
  else if (m.local && LOCAL.state === 'ready') { m.status = 'processing'; answerHere(c, m, pastMsgs(c, c.msgs.indexOf(m))); }
  else { m.local = false; m.model = ''; submit(c, m, 'light', pastMsgs(c, c.msgs.indexOf(m))); }
}
// ---- the conversation: Scout answers, or builds a prompt for the crew ----------------------
function projNote(c) { return projContext(c, 1500); }
// ---- project memory (Butch 11-21) -------------------------------------------------
// After a crew answer in a project, Scout writes one short line of what was decided;
// every new chat in that project starts with the project's notes + those lines.
// Saved on this device only, like the chats; editable under the project's Edit.
const MEM_MAX = 12;
function projContext(c, chars) {
  const p = c && c.project && DB.projects[c.project]; if (!p) return '';
  const head = 'About this project (' + p.name + ')' + (p.note ? ': ' + p.note : '.');
  const lines = [];
  let used = head.length + 60;
  for (const x of (p.memory || []).slice().reverse()) {          // newest first win the room
    const l = '- ' + x.text; if (used + l.length + 1 > chars) break; lines.unshift(l); used += l.length + 1;
  }
  return (lines.length ? head + '\nWhat we have worked out in this project so far:\n' + lines.join('\n') : head).slice(0, chars);
}
async function rememberAnswer(c, m) {
  const p = c.project && DB.projects[c.project]; if (!p || !m.content || m.remembered) return;
  m.remembered = true; save();
  const ask = (m.messages || []).filter((x) => x.role === 'user').map((x) => x.content).pop() || '';
  const prompt = `Here is a request and the answer it got, in a project called "${p.name}".\n\nRequest:\n${ask.slice(0, 600)}\n\nAnswer:\n${m.content.slice(0, 1600)}\n\n` +
    'Write ONE short line (under 25 words) with the decisions or facts from this worth remembering for later chats in this project. Only the line, no introduction.';
  let text = '';
  try {
    const j = await post('/jobs', { mode: 'light', messages: [{ role: 'user', content: prompt }], max_tokens: 60 });
    for (let i = 0; i < 120; i++) {
      await sleep(1000);
      const r = await (await fetch('/jobs/' + j.id, { cache: 'no-store' })).json();
      if (r.status === 'ready') { text = r.text || ''; break; }
      if (['failed', 'cancelled'].includes(r.status)) break;
    }
  } catch (e) {}
  text = text.replace(/<think>[\s\S]*?<\/think>/g, '').split('\n').map((x) => x.replace(/^[-*•\s"]+|"$/g, '').trim()).filter(Boolean)[0] || '';
  if (!text) text = 'Asked: ' + ask.split('\n')[0].slice(0, 120);   // Scout had nothing: at least what was asked
  p.memory = (p.memory || []).concat([{ t: Date.now(), chat: c.id, text: text.slice(0, 220) }]).slice(-MEM_MAX);
  save(); if (VIEW === 'chats') paintChats();
}
// ---- answers as formatted text (11-23; from the ChatGPT "universal renderer" handoff) ----
// marked turns the model's markdown into HTML in a detached template; only an allowlist of plain
// formatting tags is copied into the page (no images, scripts, styles or attributes besides safe
// links). Hidden <think> text never shows, even half-streamed. No marked = plain text as before.
const MD_OK = new Set('P H1 H2 H3 H4 H5 H6 UL OL LI BLOCKQUOTE PRE CODE STRONG EM DEL HR BR TABLE THEAD TBODY TR TH TD A'.split(' '));
function visibleText(t) { return String(t || '').replace(/<think>[\s\S]*?(<\/think>|$)/g, '').replace(/^\s+/, ''); }
// While an answer is still coming in, show whole lines/paragraphs only (Butch 11-24: a chunk at a
// time reads better than one word at a time); the rest appears when it finishes.
function settledText(raw, live) {
  const t = visibleText(raw);
  if (!live) return t;
  const cut = t.lastIndexOf('\n');
  if (cut > 0) return t.slice(0, cut);
  const s = t.search(/[.!?]\s[^.!?]*$/);                 // one long paragraph: whole sentences
  return t.length > 300 && s > 0 ? t.slice(0, s + 1) : '';
}
function renderBody(box, raw, live) {
  const text = settledText(raw, live);
  if (box.dataset.src === text) return;
  box.dataset.src = text;
  if (!window.marked || !text) { box.textContent = text; return; }
  try {
    const tpl = document.createElement('template');
    tpl.innerHTML = window.marked.parse(text, { gfm: true, breaks: true });
    const copy = (node, parent) => {
      if (node.nodeType === 3) { parent.append(document.createTextNode(node.data)); return; }
      if (node.nodeType !== 1) return;
      if (!MD_OK.has(node.tagName)) { parent.append(document.createTextNode(node.tagName === 'IMG' ? '[image left out]' : node.textContent)); return; }
      const e = document.createElement(node.tagName.toLowerCase());
      if (node.tagName === 'A') { const h = node.getAttribute('href') || ''; if (/^https?:\/\//i.test(h)) { e.href = h; e.rel = 'noopener noreferrer'; e.target = '_blank'; } }
      for (const c of node.childNodes) copy(c, e);
      parent.append(e);
    };
    const frag = document.createDocumentFragment();
    for (const c of tpl.content.childNodes) copy(c, frag);
    box.replaceChildren(frag);
    for (const pre of box.querySelectorAll('pre')) {
      const code = pre.querySelector('code'); if (!code) continue;
      const b = document.createElement('button'); b.type = 'button'; b.className = 'codecopy'; b.textContent = 'Copy';
      b.onclick = () => navigator.clipboard.writeText(code.textContent).then(() => { b.textContent = 'Copied ✓'; }, () => { b.textContent = 'Select to copy'; });
      pre.prepend(b);
    }
    for (const t of box.querySelectorAll('table')) { const w = document.createElement('div'); w.className = 'tablewrap'; t.replaceWith(w); w.append(t); }
  } catch (e) { box.textContent = text; }
}
// ---- export (11-21: "export as .csv" made the small Scout invent "1,1,2,3" rows) ----
// Tables in an answer are turned into a real file by the app itself: exact, instant.
function mdTables(text) {
  const out = []; let cur = null;
  for (const raw of String(text || '').split('\n')) {
    const line = raw.trim();
    if (/^\|.*\|$/.test(line)) {
      const cells = line.slice(1, -1).split('|').map((x) => x.trim().replace(/\*\*|__|`/g, ''));
      if (cells.every((x) => /^:?-{2,}:?$/.test(x))) continue;          // the |---|---| line
      (cur = cur || []).push(cells);
    } else if (cur) { if (cur.length > 1) out.push(cur); cur = null; }
  }
  if (cur && cur.length > 1) out.push(cur);
  return out;
}
function toCSV(rows) { return rows.map((r) => r.map((x) => /[",\n]/.test(x) ? '"' + x.replace(/"/g, '""') + '"' : x).join(',')).join('\r\n') + '\r\n'; }
function fileName(c, ext) { return ((c && c.title) || 'answer').replace(/[^\w\- ]+/g, '').trim().replace(/\s+/g, '_').slice(0, 40) + '.' + ext; }
function saveFile(name, text, mime) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: mime + ';charset=utf-8' })); a.download = name;
  document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
function csvOf(text) { const t = mdTables(text); return t.length ? toCSV(t.reduce((a, b) => a.concat(a.length ? [[]] : [], b), [])) : ''; }
function exportBar(parent, m) {          // under a finished answer: Copy, and Download .csv when it has a table
  const bar = el('div', 'row exportbar', parent);
  const cp = el('button', 'link', bar, 'Copy'); cp.type = 'button';
  cp.onclick = async () => { try { await navigator.clipboard.writeText(m.content || ''); cp.textContent = 'Copied ✓'; } catch (e) { cp.textContent = 'Copy failed'; } setTimeout(() => { cp.textContent = 'Copy'; }, 1800); };
  const cs = el('button', 'link', bar, 'Download .csv'); cs.type = 'button';
  cs.onclick = () => saveFile(fileName(CUR, 'csv'), csvOf(m.content), 'text/csv');
  const tx = el('button', 'link', bar, 'Save as text'); tx.type = 'button';
  tx.onclick = () => saveFile(fileName(CUR, 'txt'), m.content || '', 'text/plain');
  return () => { show(bar, m.status === 'ready' && !!m.content); show(cs, !!csvOf(m.content)); };
}
async function send(text) {
  const c = CUR; if (!c) return;
  c.version += 1;
  if (c.title === 'New chat') { c.title = text.slice(0, 48) + (text.length > 48 ? '…' : ''); paintChatHead(); }
  const b = c.build;
  if (c.change) {                       // 11-25: a change to a finished Deep Brief
    const src = c.msgs.find((x) => x.key === c.change); c.change = null;
    $('#prompt').placeholder = 'Message Scout'; grow();
    if (src && src.job) {
      pushMsg(c, { kind: 'user', content: text });
      const job = pushMsg(c, { kind: 'crew', status: 'queued', content: '', t0: Date.now(), messages: src.messages,
                               brief: src.brief, revOf: src.job, change: text });
      clip('Redoing only the parts that change touches, then rewriting the brief.', 'calling', 6000);
      return sendChange(c, job);
    }
  }
  if (/\b(export|download|save|turn|convert|give|make|send)\b[^.?!]*\b(csv|spreadsheet|excel|google sheets?)\b/i.test(text)) {
    const src = [...c.msgs].reverse().find((x) => (x.kind === 'crew' || x.kind === 'scout') && x.status === 'ready' && csvOf(x.content));
    pushMsg(c, { kind: 'user', content: text });
    if (src) {
      pushMsg(c, { kind: 'fox', pose: 'happy', text: 'Here’s the table from that answer as a CSV file, exactly as written. It opens in Excel, Numbers or Google Sheets.',
                   file: { name: fileName(c, 'csv'), text: csvOf(src.content), mime: 'text/csv' } });
    } else {
      pushMsg(c, { kind: 'fox', pose: 'surprised', text: 'There’s no table in this chat to export yet. Ask for the plan “as a table” first, then I can hand it over as a CSV file.' });
    }
    touch(c); return;
  }
  pushMsg(c, { kind: 'user', content: text });
  let plan;
  if (LOCAL.state === 'ready') plan = routeHere(text);   // Scout on this device: the words stay here
  else {
    const wait = pushMsg(c, { kind: 'fox', pose: 'thinking', pending: true, text: 'Let me think about who should take this' });
    try { plan = await post('/scout/plan', { text }); }
    catch (e) { plan = { do: 'scout', why: 'couldn’t reach the network to decide' }; }
    c.msgs.splice(c.msgs.indexOf(wait), 1);
  }
  if (plan.do === 'build') return startBuild(c, text, plan.why);
  if (plan.do === 'none') { pushMsg(c, { kind: 'fox', pose: 'surprised', text: 'I can’t answer right now: ' + plan.why, action: 'join' }); return; }
  if (plan.blocked === 'not_eligible') {
    pushMsg(c, { kind: 'fox', pose: 'front', action: 'join',
      text: `This one’s crew-sized (${plan.why}), but the crew is for friends who help carry it. I’ll give it my best shot meanwhile.`,
      sub: 'Join from this device and the crew opens up for you.' });
  } else if (plan.blocked === 'crew_down') {
    pushMsg(c, { kind: 'fox', pose: 'front', text: `This one’s crew-sized, and the crew is still warming up (${plan.blocked_why}). I’ll get it to them the moment they’re ready.` });
  }
  if (LOCAL.state === 'ready') {
    const m = pushMsg(c, { kind: 'scout', local: true, status: 'processing', content: '', t0: Date.now(), model: LOCAL.model + ' · on this device', note: 'Scout answered on this device: ' + plan.why });
    return answerHere(c, m, pastMsgs(c, c.msgs.length - 1));
  }
  const m = pushMsg(c, { kind: 'scout', status: 'queued', content: '', t0: Date.now(), note: 'Scout answered: ' + plan.why });
  submit(c, m, 'light', pastMsgs(c, c.msgs.length - 1));
}
// The same rule as the host's (mesh/friends.py route), so Scout on a device
// decides without sending the words anywhere.
function routeHere(text) {
  const r = (ST && ST.route) || { min_words: 60, keywords: [] };
  const eligible = !!(ST && ST.me && ST.me.eligible), crewUp = !!(ST && ST.crew && ST.crew.available);
  let want = 'scout', why = 'a quick one Scout can handle';
  if (/\bjust (you|scout)\b|\bquick answer\b|\bno crew\b/i.test(text)) why = 'you asked Scout to answer';
  else if (/\b(ask|call|get|bring)( in)? the crew\b|\bthink (really )?hard\b/i.test(text)) { want = 'crew'; why = 'you asked for the crew'; }
  else if (text.split(/\s+/).filter(Boolean).length >= r.min_words) { want = 'crew'; why = `a long request (${text.split(/\s+/).filter(Boolean).length} words)`; }
  else {
    const low = text.toLowerCase();
    const k = r.keywords.find((w) => new RegExp('\\b' + w.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b').test(low));
    if (k) { want = 'crew'; why = `it asks for deeper work (“${k}”)`; }
  }
  if (want === 'crew' && eligible && crewUp) return { do: 'build', why };
  if (want === 'crew') return { do: 'scout', why, blocked: eligible ? 'crew_down' : 'not_eligible', blocked_why: eligible ? ((ST && ST.crew && ST.crew.why) || '') : '' };
  return { do: 'scout', why };
}
async function answerHere(c, m, history) {
  let stopped = false;
  m.stop = () => { stopped = true; };
  try {
    const pc = projContext(c, 600);
    await LOCAL.scout.generate((pc ? [{ role: 'system', content: pc }] : []).concat(scoutContext(history, pc.length)), 400, (piece) => { m.content = (m.content || '') + piece; upd(c); if (CUR === c && VIEW === 'chat') window.scrollTo(0, document.body.scrollHeight); }, () => stopped);
    m.status = 'ready'; m.doneAt = Date.now();
  } catch (e) { m.status = 'failed'; m.error = 'Scout on this device had a problem: ' + e.message; }
  delete m.stop; touch(c); upd(c);
}
// 12-02 (Butch: a normal answer on the iPad "was actually pretty quick"): normal is the default;
// Deep Brief is one tap on the switch, and a device that turned it on keeps it on
let DEEP = store.get('ndc_deep', false);
let EFFORT = store.get('ndc_effort', 'short') === 'full' ? 'full' : 'short';
// 12-01 (Butch: Effort is a sub-setting of the Deep switch, in the chat): the ▾ menu beside it
function paintEffort() { for (const b of document.querySelectorAll('[data-effort]')) b.setAttribute('aria-pressed', b.dataset.effort === EFFORT ? 'true' : 'false'); }
window.setEffort = (e) => { EFFORT = e === 'full' ? 'full' : 'short'; store.set('ndc_effort', EFFORT); paintEffort(); setTimeout(() => closeDeepMenu(), 250); };
function closeDeepMenu() { const m = $('#deep-menu'), b = $('#deep-more'); if (m) m.hidden = true; if (b) b.setAttribute('aria-expanded', 'false'); }
window.toggleDeepMenu = () => {
  const m = $('#deep-menu'), b = $('#deep-more'); if (!m || !b) return;
  if (!m.hidden) return closeDeepMenu();
  paintEffort(); m.hidden = false; b.setAttribute('aria-expanded', 'true');
  const r = b.getBoundingClientRect(), w = m.offsetWidth, h = m.offsetHeight;
  m.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, r.right - w + 12)) + 'px';
  m.style.top = Math.max(8, r.top - h - 10) + 'px';
};
document.addEventListener('click', (e) => { const m = $('#deep-menu'); if (m && !m.hidden && !e.target.closest('#deep-menu, #deep-more')) closeDeepMenu(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDeepMenu(); });
function paintMode() { paintEffort(); const more = $('#deep-more'); if (more) { more.hidden = !DEEP; if (!DEEP) closeDeepMenu(); } const b = $('#mode-btn'); if (!b) return; b.setAttribute('aria-checked', DEEP ? 'true' : 'false'); b.title = DEEP ? 'Deep Brief is on: the crew splits big questions into parts it answers at once. Tap for a normal answer.' : 'Deep Brief is off: normal answers. Tap to turn it on.'; }
window.toggleDeep = () => {
  if (DEEP) { $('#mode-back').hidden = false; $('#mode-pop').hidden = false; return; }   // turning it off: say why first
  DEEP = true; store.set('ndc_deep', true); paintMode(); clip('Deep Brief is on: big questions get split into parts the crew answers at once.', 'happy', 5000);
};
window.closeMode = (useNormal) => {
  $('#mode-back').hidden = true; $('#mode-pop').hidden = true;
  if (useNormal) { DEEP = false; store.set('ndc_deep', false); paintMode(); }
};
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && $('#mode-pop') && !$('#mode-pop').hidden) closeMode(false); });
setTimeout(paintMode, 0);
function startBuild(c, goal, why) {
  // 11-25 Deep Brief (Butch): no questions first and no rewrite. The request goes straight
  // to the crew: Scout plans the questions, the crew answers them in parallel waves and
  // writes one brief, with things you didn't ask about.
  c.build = { goal, auto: true };
  // 12-01 (Butch, iPad: "the whole screen is full of this nonsense"): one short line
  pushMsg(c, { kind: 'fox', pose: 'calling', text: DEEP ? 'This one’s for the crew. I’ll ping you when your brief is ready.' : 'This one’s for the crew. I’ll ping you when the answer is ready.' });
  clip('Planning the questions for the crew…', 'thinking', 5000);
  const note = projNote(c).trim();
  const brief = goal.trim() + (note ? '\n\n' + (note.startsWith('About this project') ? note : 'About this project: ' + note).slice(0, 1600) : '');
  sendBrief(pushMsg(c, { kind: 'brief', text: brief, sent: false, auto: true }));
}
function startOver(m) {
  const c = CUR; c.build = null; m.sent = true; m.cancelled = true;
  pushMsg(c, { kind: 'fox', pose: 'front', text: 'No problem, scrapped it. What do you want to do instead?' });
  $('#prompt').placeholder = 'Message Scout'; grow();
}
function sendBrief(m) {
  const c = CUR; if (!c || m.sent) return;
  m.text = (m.text || '').trim(); if (!m.text) return;
  const auto = !!(c.build && c.build.auto);
  m.sent = true; c.build = null;
  if (!auto) pushMsg(c, { kind: 'fox', pose: 'happy', text: 'The crew has got all it needs to know, be back soon!',
    sub: 'Firing up the crew to work on this for you. I’ll let you know when your answer is ready, so feel free to keep browsing or start another chat.' });
  const goalAt = c.msgs.findIndex((x) => x.key === m.key);
  const messages = pastMsgs(c, goalAt).concat([{ role: 'user', content: m.text }]);
  const joining = WK.started && !isOnline() && WK.cls !== 'err' && !(ST && ST.me && ST.me.eligible);
  const job = pushMsg(c, { kind: 'crew', status: joining ? 'waiting' : 'queued', content: '', t0: Date.now(), messages, brief: m.key, deep: DEEP, effort: EFFORT });
  $('#prompt').placeholder = 'Message Scout'; grow();
  if (joining) { clip('Your device is still joining. The brief goes to the crew by itself the moment it’s in.', 'map', 8000); return; }
  clip('Firing up the crew! I’ll let you know when your answer is ready.', 'calling', 7000);
  submit(c, job, 'heavy', messages);
}
function askCrewInstead(m) {
  const c = CUR; m.escalated = true;
  const i = c.msgs.indexOf(m), q = [...c.msgs.slice(0, i)].reverse().find((x) => x.kind === 'user');
  if (!q) return;
  pushMsg(c, { kind: 'user', content: 'Ask the crew instead' });
  startBuild(c, q.content, 'you asked for the crew');
}
// ---- composer -------------------------------------------------------------------------
// 11-29: clicking into the question box starts loading what this device needs to ask privately,
// so it's usually ready by the time the question is typed
document.addEventListener('focusin', (e) => { if (e.target && e.target.id === 'prompt' && window.NDC_PREFETCH) window.NDC_PREFETCH(); });
let growTwin = null;
function grow() {
  const ta = $('#prompt'); ta.style.height = 'auto';
  let h = ta.scrollHeight;
  if (!ta.value && ta.placeholder) {
    // measure the hint on an invisible copy: putting it into the real box and taking
    // it out again left ghost text on iPhone Safari (11-21, overlapping hints)
    if (!growTwin) { growTwin = document.createElement('textarea'); growTwin.setAttribute('aria-hidden', 'true'); growTwin.tabIndex = -1;
      growTwin.style.cssText = 'position:absolute;left:-9999px;top:0;visibility:hidden;height:auto;overflow:hidden'; document.body.appendChild(growTwin); }
    const cs = getComputedStyle(ta);
    for (const k of ['font', 'letterSpacing', 'padding', 'border', 'boxSizing', 'lineHeight']) growTwin.style[k] = cs[k];
    growTwin.style.width = ta.clientWidth + 'px'; growTwin.value = ta.placeholder; h = growTwin.scrollHeight;
  }
  ta.style.height = Math.min(160, h) + 'px';
}
window.addEventListener('resize', () => grow());
function wireComposer() {
  const f = $('#ask'), ta = $('#prompt');
  let idle;
  ta.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); f.requestSubmit(); } });
  ta.addEventListener('input', () => { grow(); document.body.classList.add('typing'); clearTimeout(idle); idle = setTimeout(() => document.body.classList.remove('typing'), 1200); });
  f.addEventListener('submit', (ev) => {
    ev.preventDefault(); const t = ta.value.trim(); if (!t) return; ta.value = ''; grow();
    if (VIEW !== 'chat' || !CUR) { CUR = newChat(); location.hash = 'chat/' + CUR.id; }
    send(t);
  });
}
// ---- this device: the check + joining the crew (the real engine, /shader.js) -------------------
// Each stage is keyed off a real line the engine prints (mesh/webbk.py), never a timer.
const ORDER = ['identify', 'connect', 'speed', 'memory', 'load', 'online'];
const WK = { phase: '', cls: '', lines: [], layers: '', dl: '', pct: 0, work: '', now: '', awake: '', name: '', started: false,
  ident: null, speed: '', mem: '', proven: 0, planned: 0, partial: '', cheered: false };
const isOnline = () => WK.phase === 'online' || WK.phase === 'work';
// Scout on this device (automatic): the device check decided (its 'Scout can run
// on this device' line, saved as qm_scout_local); once the crew slice is in,
// Scout's whole small model loads here in the background. Until it is ready, or
// if it fails, Scout answers from the network as before.
const LOCAL = { state: 'off', model: '', why: '', pct: 0, proven: '', scout: null };
async function startScoutHere() {
  if (LOCAL.state !== 'off') return;
  let dec = store.get('qm_scout_local', null);
  if (!dec || !dec.ok) { LOCAL.why = dec && dec.why ? dec.why : 'not checked yet'; return; }
  const crashed = store.get('qm_scout_crash', 0);
  if (crashed && Date.now() - crashed < 24 * 3600e3) { LOCAL.state = 'failed'; LOCAL.why = 'this page was closed while loading Scout last time, so Scout uses the network today'; return; }
  LOCAL.state = 'loading'; LOCAL.model = dec.model || 'Scout';
  if (VIEW === 'gear') paintGear();
  try {
    const info = await (await fetch('/scout/local/info?kind=' + deviceKind())).json();
    if (!info.available) throw new Error(info.why || 'Scout’s small model isn’t available right now');
    const mod = await loadShader();
    store.set('qm_scout_crash', Date.now());          // cleared when the load finishes: a killed page leaves it
    LOCAL.scout = await mod.startLocalScout({ info, say });
    store.set('qm_scout_crash', 0);
    LOCAL.state = 'ready'; LOCAL.model = LOCAL.scout.model;
    clip('Scout now runs right on this device. Quick answers never leave it.', 'happy', 8000);
  } catch (e) {
    store.set('qm_scout_crash', 0);
    LOCAL.state = 'failed'; LOCAL.why = (e && e.message ? e.message : String(e)).slice(0, 160);
  }
  if (VIEW === 'gear') paintGear();
}
// The page's engine code. Retries with a fresh URL: a failed module fetch is remembered by the
// browser for the page's life, so retrying the same URL fails again (iPhone, 11-22).
let SHADER = null;
function loadShader() {
  if (!SHADER) SHADER = (async () => {
    let last;
    for (let i = 0; i < 3; i++) {
      try { return await import(i ? '/shader.js?r=' + Date.now() : '/shader.js'); }
      catch (e) { last = e; await sleep(1500 * (i + 1)); }
    }
    SHADER = null;
    throw new Error('couldn’t load this page’s code (' + (last && last.message ? last.message : last) + '). Reload the page.');
  })();
  return SHADER;
}
function wstep(k, cls) { if (WK.phase !== k) WK.stepAt = Date.now(); WK.phase = k; WK.cls = cls || 'now'; }
// 11-27: while a step runs, its ring spins and its time counts up, so it never looks stuck
// the home Contribute strip follows the device: gone once it starts, or once status says it's the host
setInterval(() => { if (VIEW === 'home' && !!$('#home-join') !== (!WK.started && !!token() && !(ST && ST.me && ST.me.host))) paintHome(); }, 1000);
setInterval(() => { if (WK.started && !isOnline() && WK.cls !== 'err') { if (VIEW === 'welcome') paintWelcome(); if (VIEW === 'gear') paintGear(); } }, 1000);
function say(s) {
  const plain = String(s).replace(/<[^>]+>/g, '');
  WK.lines.push(plain); if (WK.lines.length > 60) WK.lines.shift();
  let m;
  if (plain.startsWith('scout: ')) {         // Scout loading on this device (after the crew slice)
    if ((m = plain.match(/downloading (\d+)\/(\d+) MB/))) LOCAL.pct = +m[2] ? Math.round(100 * m[1] / m[2]) : 0;
    else if ((m = plain.match(/layer \d+ proven \((\d+) of (\d+)\)/))) LOCAL.proven = `${m[1]} of ${m[2]}`;
    if (VIEW === 'gear') paintGear();
    return;
  }
  if ((m = plain.match(/^Scout can run on this device \(([^,]+), about (\d+) ms per word\)/))) WK.scoutLocal = { ok: true, model: m[1], ms: +m[2] };
  else if ((m = plain.match(/^Scout will use the network: (.*)$/))) WK.scoutLocal = { ok: false, why: m[1] };
  // A device that was already in (online or standby) and briefly reconnects stays quiet: no
  // "connecting…" strip unless it is still out after 20 s (Butch 11-24: the phone flashed it every
  // few seconds while working fine). The setup steps it re-runs on rejoin stay silent too.
  if (WK.cheered && /^(connecting as|connected to coordinator|host gone|lost touch)/.test(plain)) {
    WK.reconnecting = WK.reconnecting || Date.now();
    clearTimeout(WK.reconnectT);
    WK.reconnectT = setTimeout(() => {
      if (WK.reconnecting && !isOnline()) { WK.now = 'Lost touch with the network. Reconnecting by itself; keep this tab open.'; paintStrip(); paintPulse(); }
      WK.reconnecting = 0;
    }, 20000);
    return;
  }
  if (WK.cheered && WK.reconnecting && Date.now() - WK.reconnecting < 20000 &&
      /^(measuring this device|this looks like|memory test|layers: |using saved layers|checking saved layers)/.test(plain)) return;
  if (plain.startsWith('connecting as')) wstep('connect');
  else if (plain === 'connected to coordinator') wstep('connect');
  else if (plain.startsWith('measuring this device')) wstep('speed');
  else if ((m = plain.match(/^this looks like: (.*)$/))) { if (!WK.ident) WK.ident = { label: m[1] }; }
  else if ((m = plain.match(/^memory test: (\d+)(?: of (\d+))? MB (ok|held)/))) { wstep('memory'); WK.memAt = +m[1]; if (m[2]) WK.memCap = +m[2]; if (m[3] === 'held') { WK.mem = m[1]; WK.memCap = 0; } }
  else if (plain.startsWith('memory test was cut off')) wstep('memory');
  else if ((m = plain.match(/^speed: ([\d.]+) ms per layer(?:, memory (\d+) MB)?/))) { WK.speed = m[1]; if (m[2]) WK.mem = m[2]; wstep('load'); }
  else if ((m = plain.match(/^assigned "([^"]*)" — layers (\d+):(\d+)/))) { wstep('load'); WK.layers = `${m[2]}–${m[3]}`; WK.proven = 0; WK.planned = m[3] - m[2]; WK.dl = ''; WK.pct = 0; WK.pool = / \(Scout\)$/.test(plain) ? 'scout' : 'crew'; }
  else if ((m = plain.match(/^layer (\d+) proven \((\d+) of (\d+)\)/))) { wstep('load'); WK.proven = +m[2]; WK.planned = +m[3]; WK.partial = ''; }
  else if ((m = plain.match(/^stopped at layer (\d+): (.*)\. This device holds (\d+)/))) {
    WK.partial = `Stopped before trouble at layer ${m[1]} (${m[2]}). This device holds ${m[3]} layer${m[3] === '1' ? '' : 's'}; the network is re-planning around that.`; }
  else if (plain.startsWith('checking saved layers')) wstep('load');
  else if ((m = plain.match(/^(downloading|loading saved layers) (\d+)\/(\d+) MB/))) { wstep('load'); WK.dl = (m[1] === 'downloading' ? '' : 'from this device: ') + `${m[2]} / ${m[3]} MB`; m = [m[0], m[2], m[3]]; WK.pct = +m[2] ? Math.min(100, 100 * m[1] / m[2]) : 0; }
  else if (plain.startsWith('using saved layers')) { wstep('load'); WK.dl = 'already packed on this device'; WK.pct = 100; }
  else if (/^layers \d+:\d+ ready on this device/.test(plain)) {
    wstep('online'); WK.pct = 100; WK.dl = '';
    // served from the copy Scout already runs here (no download, no layer-by-layer
    // proving): count them as proven (11-21: the PC sat at "0 of 28 proven")
    if (/same copy Scout uses here/.test(plain)) { WK.proven = WK.planned; WK.sharedScout = true; }
    setTimeout(startScoutHere, 300); }
  else if (/^forward #\S+ done/.test(plain)) { if (isOnline()) WK.phase = 'work'; WK.work = 'working now'; }
  else if (plain.startsWith('no free seat')) { wstep('load'); WK.layers = ''; WK.now = 'The crew is full right now, so you’re on standby. I’ll check again shortly.'; }
  else if (plain.startsWith('tab backgrounded')) { WK.work = 'paused: this tab is in the background'; WK.paused = true; }
  else if (plain.startsWith('host gone') || plain.startsWith('lost touch')) wstep('connect', 'err');
  else if (plain.startsWith('couldn’t load this page')) wstep(WK.phase || 'load', 'err');
  else if (plain.startsWith('GPU device lost') || plain.startsWith('worker stopped')) wstep(WK.phase && WK.phase !== 'work' ? WK.phase : 'load', 'err');
  if (!plain.startsWith('tab backgrounded') && WK.paused && !/^<-/.test(plain)) WK.paused = false;
  if (!plain.startsWith('tab backgrounded') && !/^<-|^screen kept on|keep-awake/.test(plain)) WK.lastAt = Date.now();   // setup moved
  if (plain.startsWith('screen kept on')) WK.awake = '☀ screen stays on';
  else if (plain.includes('keep this screen on') || plain.includes('could not keep the screen on')) WK.awake = 'screen may sleep';
  if (plain.startsWith('host gone') || plain.startsWith('lost touch')) WK.now = 'Lost touch with the network. Reconnecting by itself; keep this tab open.';
  else if (plain.startsWith('couldn’t load this page')) WK.now = 'This device ' + plain;
  else if (plain.startsWith('GPU device lost') || plain.startsWith('worker stopped')) WK.now = 'This device hit a problem (' + plain + '). It will try again with a smaller load.';
  else if (WK.partial && /^stopped at layer/.test(plain)) WK.now = WK.partial;
  else if (WK.cls !== 'err' && !/^<-|^forward #|screen kept on|keep this screen on|keep the screen on/.test(plain)) WK.now = plain;
  if (isOnline() && !WK.cheered) {
    WK.cheered = true;
    if (!WK.quiet) { if (VIEW === 'welcome') paintWelcome(); cheer(); }   // a returning device rejoins without a party
    afterOnline();
  }
  paintWelcome(); paintPulse(); paintStrip(); if (VIEW === 'gear') paintGear();
}
// phone or computer, for Scout on the device (Decision #178: phones only). iPadOS reports
// itself as a Mac, so a touch screen on "Macintosh" counts as a tablet (phone class).
// 12-02 (Fastlane alpha: visitors contributed for a few minutes, then closed the page): a device helps
// only while its page is open; a phone also pauses when it switches apps or locks
function keepOpenTip() {
  return deviceKind() === 'phone'
    ? 'Keep this page open on screen while you can: a phone pauses helping when you switch apps or lock it.'
    : 'Leave this tab open, in the background is fine: your computer helps only while the page is open.';
}
function deviceKind() {
  const ua = navigator.userAgent || '';
  return /iPhone|iPad|iPod|Android/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1) ? 'phone' : 'computer';
}
function token() {
  const t = new URLSearchParams(location.search).get('token');
  if (t) { store.set('ndc_token', t); return t; }
  return store.get('ndc_token', '');
}
// "Contribute my device": identify it, then hand it to the engine (join the
// camp, speed + memory test, layers one at a time). quiet = a returning device
// rejoining in the background (no narration needed).
async function joinCrew(quiet) {
  if (WK.started) return; const t = token(); if (!t) return;
  WK.started = true; WK.quiet = !!quiet; store.set('ndc_joined', '1');
  if (!new URLSearchParams(location.search).get('token')) history.replaceState(null, '', '?token=' + encodeURIComponent(t) + location.hash);
  if (!quiet) {
    wstep('identify'); paintWelcome();
    const t0 = Date.now();
    await identifyMe();
    await sleep(Math.max(0, 900 - (Date.now() - t0)));   // long enough to read the answer
  }
  try {
    const mod = await loadShader();
    window.clearSaved = () => mod.clearSavedSlices(say);
    globalThis.QM_NO_AWAKE_BANNER = true;   // every tap in the app asks for the screen lock
    const page = mod.startWorkerPage({ say, reload: selfReload, getLocalEngine });
    WK.name = page.name;
  } catch (e) { say(String(e && e.message ? e.message : e)); }
  paintWelcome();
}
// The host asks this device to serve Scout's pool: if it runs Scout for itself
// (or is about to), hand over that same copy. Null = load Scout's slices normally.
async function getLocalEngine(h) {
  const dec = store.get('qm_scout_local', null);
  if (!dec || !dec.ok) return null;
  let info = null;
  try { info = await (await fetch('/scout/local/info?kind=' + deviceKind())).json(); } catch (e) { return null; }
  if (!info.available || info.model !== h.model || h.start !== 0 || h.end !== info.layers) return null;
  if ((info.sessions || 2) < 2) return null;   // room for its owner only (11-23): friends use the host's Scout
  WK.servesScout = true;
  startScoutHere();
  for (let i = 0; i < 900 && LOCAL.state === 'loading'; i++) await sleep(500);
  return LOCAL.state === 'ready' && LOCAL.scout ? LOCAL.scout.engine : null;
}
window.startHelping = () => {
  // 11-21: setup runs in the background; the user starts with Scout right away
  joinCrew(false);
  store.set('ndc_seen', true);
  go('home');
  setTimeout(() => clip('While I set up your device, tell me what you want to do today. Quick questions I can answer right away.', 'happy', 9000), 500);
};
window.clearSaved = () => loadShader().then((m) => m.clearSavedSlices(say));
// progress shows on the card itself: before Contribute the page has no status line (11-22)
var MOVE_MSG = '';   // var: the Gear card can paint before this line runs
const moveSay = (t) => { MOVE_MSG = String(t); say(t); if (VIEW === 'gear') paintGear(); };
window.exportSaved = () => { moveSay('pick a folder…'); return loadShader().then((m) => m.exportSavedSlices(moveSay)); };
window.importSaved = () => { moveSay('pick the folder with the layer files…'); return loadShader().then((m) => m.importSavedSlices(moveSay)); };
// What this device is: the real signature, read from the browser, matched by the
// host (mesh/devices.py). No download.
async function identifyMe() {
  try {
    const mod = await loadShader();
    if (!mod.collectSignature) return;
    const sig = await mod.collectSignature();
    const r = await fetch('/device/identify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(sig) });
    if (r.ok) { WK.ident = await r.json(); paintWelcome(); }
  } catch (e) { /* the steps just say "Identify your device" */ }
}
window.stopHelping = () => { try { localStorage.removeItem('ndc_joined'); } catch (e) {} location.replace(location.pathname + '#gear'); selfReload(); };
const a_an = (w) => (/^[AEIOU]/i.test(w) ? 'an ' : 'a ') + w;
// The setup strip under the header: where the background setup is, tap for the
// full checklist. Gone a few seconds after the hooray.
function stageText() {
  const id = WK.ident;
  if (WK.cls === 'err') return 'Setup hit a bump: ' + (WK.now || 'tap for details');
  if (WK.paused) return 'Setup paused while you’re away. It carries on when you come back.';
  return ({ identify: 'Setting up your device: identifying it…',
            connect: 'Setting up' + (id ? ` your ${id.confidence === 'exact' || id.confidence === 'confirmed' ? id.label : 'device'}` : '') + ': connecting…',
            speed: 'Setting up: testing speed…', memory: 'Setting up: testing memory…',
            load: WK.planned ? `Setting up: loading layers, ${WK.proven} of ${WK.planned} proven` : 'Setting up: getting your share of the work…',
          }[WK.phase]) || 'Setting up your device…';
}
function paintStrip() {
  const st = $('#setup-strip'); if (!st) return;
  const hp = $('#home-h1');
  if (hp && Date.now() > heroQuoteUntil) {
    const setting = WK.started && !isOnline();
    const h = setting ? 'While I set up your device, tell me what you want to do today.' : 'Hey friend! What do you want to do today?';
    const p = setting ? 'The first setup takes a few minutes; after that it’s quick. Quick questions I can answer right away.'
                      : 'Type it below. Quick questions I answer myself; bigger ones go to the crew, friends’ devices working together. Flip on Deep for a full brief.';
    if (hp.textContent !== h) hp.textContent = h;
    if ($('#home-p').textContent !== p) $('#home-p').textContent = p;
  }
  const on = WK.started && (!WK.quiet || WK.cls === 'err') && !(isOnline() && WK.stripDone) && VIEW !== 'welcome';
  st.hidden = !on; if (!on) return;
  st.className = isOnline() ? 'done' : WK.cls === 'err' ? 'err' : WK.paused ? 'paused' : '';
  const t = isOnline() ? (WK.standby ? 'You’re in! On standby until the crew needs this device.' : 'Hooray! You’re online and contributing.') : stageText();
  if ($('#strip-t').textContent !== t) $('#strip-t').textContent = t;
  const pct = isOnline() ? 100 : Math.round(100 * (Math.max(0, ORDER.indexOf(WK.phase)) + (WK.phase === 'load' && WK.planned ? WK.proven / WK.planned : 0)) / ORDER.length);
  $('#strip-bar').style.width = pct + '%';
}
function afterOnline() {
  setTimeout(() => { WK.stripDone = true; paintStrip(); }, 5000);
  setTimeout(sendWaitingBriefs, 600);       // briefs held for the device to finish joining
}
// A brief sent before this device finished joining waits here, then goes by itself.
async function sendWaitingBriefs() {
  if (!(ST && ST.me && ST.me.eligible)) { await refresh(); }
  if (!(ST && ST.me && ST.me.eligible)) { setTimeout(sendWaitingBriefs, 2000); return; }
  for (const c of Object.values(DB.chats)) for (const m of c.msgs) {
    if (m.kind === 'crew' && m.status === 'waiting') {
      m.status = 'queued'; m.t0 = Date.now(); upd(c);
      clip('Your device is in! Sending your brief to the crew now.', 'calling', 6000);
      submit(c, m, 'heavy', m.messages);
    }
  }
}
function stepsHTML() {
  const i = ORDER.indexOf(WK.phase === 'work' ? 'online' : WK.phase);
  const id = WK.ident;
  const labels = {
    identify: 'Identify your device' + (id ? ' · ' + id.label : ''),
    connect: 'Connect to the network',
    speed: 'Speed test' + (WK.speed ? ` · ${WK.speed} ms per layer` : ''),
    memory: 'Memory test' + (WK.mem ? ` · ${WK.mem} MB held` : ''),
    load: WK.sharedScout ? 'Scout runs on this device and answers friends from the same copy' : 'Load and prove your layers' + (WK.layers ? ` · ${WK.pool === 'scout' ? 'Scout’s ' : ''}layers ${WK.layers}` : '') + (WK.planned ? ` · ${WK.proven} of ${WK.planned} proven` : '') + (WK.dl && WK.pct < 100 ? ' · ' + WK.dl : ''),
    online: 'Online and contributing' + (WK.pool === 'scout' ? ' · carrying Scout for others' : '') + (WK.work ? ' · ' + WK.work : '') };
  return ORDER.map((k, j) => {
    const cls = j < i || (k === 'online' && isOnline()) ? 'done' : j === i ? WK.cls : '';
    const secs = cls === 'now' && WK.stepAt ? Math.round((Date.now() - WK.stepAt) / 1000) : 0;
    // how far this step is, when it can tell: loading = layers proven + the one downloading
    // spin while a step gets ready; fill with the real share once it can be measured (Butch 11-27):
    // memory = MB proven of the target, load = download so far of the whole range (or layers proven)
    const prog = cls !== 'now' ? 0
      : k === 'memory' ? (WK.memCap ? Math.min(99, 100 * (WK.memAt || 0) / WK.memCap) : 0)
      : k === 'load' ? Math.min(99, Math.max(WK.pct > 0 && WK.pct < 100 ? WK.pct : 0, WK.planned ? 100 * WK.proven / WK.planned : 0)) : 0;
    const took = cls === 'now' ? (prog > 0 ? `${Math.round(prog)}%` : '') + (secs >= 5 ? (prog > 0 ? ' · ' : '') + (secs < 120 ? secs + ' s' : Math.round(secs / 60) + ' min') : '') : '';
    return `<li data-k="${k}" class="${cls}${prog > 0 ? ' fill' : ''}"${prog > 0 ? ` style="--p:${prog.toFixed(1)}"` : ''}><span class="ic">${cls === 'done' ? '✓' : j + 1}</span><span style="flex:1">${esc(labels[k])}${took ? `<span class="took">${took}</span>` : ''}` +
      (k === 'load' && WK.dl && WK.pct < 100 ? `<div class="bar"><i style="width:${WK.pct}%"></i></div>` : '') + '</span></li>';
  }).join('');
}
function cheer() {   // the hooray: confetti from Scout (big on the setup screen, in the corner elsewhere)
  const onWelcome = VIEW === 'welcome';
  // Home on a phone: the strip already says Hooray and the big Scout is right
  // there, so the confetti comes from him and no corner bubble covers the page
  const phoneHome = VIEW === 'home' && innerWidth < 700;
  if (!onWelcome && !phoneHome) {
    clip('Hooray! You’re online and contributing!' + (WK.pool === 'scout' ? ' This device carries part of me for friends whose phones can’t run me alone.' : '') +
      (WK.scoutLocal && WK.scoutLocal.ok ? ' I’m loading myself onto this device too.' : ''), 'complete', 8000, true);
    $('#clippy').classList.add('talking');
  }
  const box = onWelcome ? $('#welcomebox .hero') : phoneHome ? $('#v-home .hero') : $('#clippy'); if (!box) return;
  const c = el('div', 'confetti', box); c.setAttribute('aria-hidden', 'true');
  const colors = ['#f47a27', '#2d7b4c', '#f6c84a', '#63b9e7', '#f58e89'];
  for (let n = 0; n < 28; n++) {
    const b = el('i', '', c);
    b.style.cssText = `--dx:${(Math.random() * 2 - 1) * 220}px;--dy:${-80 - Math.random() * 160}px;--r:${Math.random() * 720 - 360}deg;background:${colors[n % 5]};animation-delay:${Math.random() * .15}s`;
  }
  setTimeout(() => c.remove(), 2200);
  clearTimeout(cheer.h);
  if (onWelcome) cheer.h = setTimeout(() => { if (VIEW === 'welcome') finishWelcome(); }, 3800);
}
// Built once per mode, then updated in place: replacing the buttons on every engine
// line could swallow a tap that landed mid-redraw, and wiped the rename box.
function paintWelcome() {
  const box = $('#welcomebox'); if (!box || VIEW !== 'welcome') return;
  const isHost = !!(ST && ST.me && ST.me.host), t = token();
  const ready = isOnline(), err = WK.started && WK.cls === 'err', id = WK.ident;
  let pose = 'front', h1 = 'Hey friend! This runs on friends, not data centers.',
    p = 'To use the crew, you lend it a little of this device’s power while this page is open. Everyone who pitches in can ask the crew for big jobs. Ready to help?';
  if (isHost) { pose = 'rally'; h1 = 'This Mac is the host.'; p = 'It coordinates the crew, so it doesn’t join as a device. Here’s how the network looks right now.'; }
  else if (err) { pose = 'surprised'; h1 = 'Hmm, a bump on the trail.'; p = WK.now; }
  else if (ready) { pose = 'complete'; h1 = 'Hooray! You’re online and contributing!';
    p = 'Thanks for pitching in. The crew is stronger with you in it.' + (WK.scoutLocal && WK.scoutLocal.ok ? ' This device is quick enough to run Scout itself too, so quick answers will stay right here.' : '') + ' ' + keepOpenTip() + ' Taking you home…'; }
  else if (WK.started) {
    const nm = id && id.confidence !== 'unknown' ? (id.confidence === 'narrowed' ? 'one of: ' + id.label : a_an(id.label)) : 'this device';
    ({ identify: () => { pose = 'thinking'; h1 = 'Identifying your device…'; p = 'Reading what this device says about itself.'; },
       connect: () => { pose = 'front'; h1 = id ? `Ooh, ${nm.length > 48 ? 'nice' : nm}! Saying hi to the network…` : 'Saying hi to the network…'; p = 'Connecting this device to the crew.'; },
       speed: () => { pose = 'thinking'; h1 = 'Testing your speed…'; p = 'Timing a quick job on the graphics chip.'; },
       memory: () => { pose = 'thinking'; h1 = 'Testing your memory…'; p = 'Reserving graphics memory in small steps, starting carefully for this kind of device.'; },
       load: () => { pose = 'map'; h1 = WK.planned ? 'Loading your share, one layer at a time…' : 'Getting your share of the work…';
         p = WK.partial || (WK.planned ? `${WK.proven} of ${WK.planned} layers proven. Each one is tested before the next downloads. First time only, this takes a while: go brew some coffee, dust off the Bible and ponder why we don’t tar and feather politicians anymore. Next time they’re already saved here.` : (WK.now || 'The network is deciding which layers fit this device.')); },
    }[WK.phase] || (() => { pose = 'thinking'; h1 = 'Getting started…'; p = ''; }))();
  }
  else if (!t) { pose = 'surprised'; h1 = 'I need your invite link to join.'; p = 'Open the invite link your friend shared (it ends in ?token=…). You can still look around first.'; }
  const mode = isHost ? 'host' : 'device';
  if (box.dataset.mode !== mode) {
    box.dataset.mode = mode;
    box.innerHTML = `<section class="hero"><img class="fox" id="joinfox" alt="Scout the fox"><div class="say big"><h1 id="wl-h1"></h1><p id="wl-p"></p></div></section>` + (isHost
      ? `<div class="card"><ol class="steps" id="hoststeps"></ol><div class="row" style="margin-top:14px"><button class="btn" id="wl-go" onclick="finishWelcome()">Let’s go</button></div></div>`
      : `<div class="row" style="margin:6px 0 14px"><button class="btn green big-cta" id="joinbtn" onclick="startHelping()">Contribute my device</button>
        <button class="link" id="wl-look" onclick="finishWelcome()"></button></div>
      <p class="note" id="wl-cost" style="margin:-6px 0 14px">Uses this device’s graphics chip and downloads a few hundred MB of model layers, only while this page is open. Leave any time by closing the tab.</p>
      <div class="card" id="wl-card"><div class="row"><b id="me"></b><button class="link" id="rename" onclick="renameDev()">rename</button><span class="spacer"></span><span class="note" id="awake"></span>
        <svg class="gearspin" id="wl-gears" viewBox="0 0 64 44" aria-hidden="true"><g class="g1"><path d="M22 4l3 0 1 5 4 2 4-3 2 2-3 4 2 4 5 1 0 3-5 1-2 4 3 4-2 2-4-3-4 2-1 5-3 0-1-5-4-2-4 3-2-2 3-4-2-4-5-1 0-3 5-1 2-4-3-4 2-2 4 3 4-2z"/><circle cx="23.5" cy="20.5" r="5"/></g>
          <g class="g2"><path d="M47 18l2 0 1 3 2 1 3-2 1 1-2 3 1 2 3 1 0 2-3 1-1 2 2 3-1 1-3-2-2 1-1 3-2 0-1-3-2-1-3 2-1-1 2-3-1-2-3-1 0-2 3-1 1-2-2-3 1-1 3 2 2-1z"/><circle cx="48" cy="30" r="3.4"/></g></svg></div>
      <div id="renamebox"></div><ol class="steps" id="steps"></ol>
      <a class="note" id="identfix" target="_blank" rel="noopener">Not your device? Tell Scout what it is</a>
      <p class="note" id="nowline" aria-live="polite" style="margin:12px 0 0"></p>
      <div class="row" style="margin-top:14px"><button class="btn" id="wl-go" onclick="finishWelcome()">Go to home now →</button>
        <button class="btn alt small" id="wl-bg" onclick="finishWelcome()">Keep going in the background</button></div>
      <details class="log" style="margin-top:10px"><summary class="note">Details</summary><pre id="log"></pre></details></div>`);
  }
  const img = $('#joinfox');
  if (img.dataset.pose !== pose) { img.dataset.pose = pose; img.src = fox(pose); img.className = 'fox ' + (pose === 'complete' ? 'anim-hooray' : pose === 'thinking' || pose === 'map' ? 'anim-think' : 'anim-idle'); }
  const set = (sel, v) => { const e = $(sel); if (e && e.textContent !== v) e.textContent = v; };
  set('#wl-h1', h1); set('#wl-p', p);
  if (isHost) {
    const html = `<li class="done"><span class="ic">✓</span><span>Network reachable</span></li>
      <li class="${ST.crew.available ? 'done' : 'now'}"><span class="ic">${ST.crew.available ? '✓' : '2'}</span><span>Crew model: ${esc(ST.crew.model)} · ${ST.crew.available ? 'ready' : esc(ST.crew.why)}</span></li>
      <li class="${ST.scout.available ? 'done' : 'now'}"><span class="ic">${ST.scout.available ? '✓' : '3'}</span><span>Scout’s model: ${esc(ST.scout.model || 'off')} · ${ST.scout.available ? 'ready' : esc(ST.scout.why)}</span></li>
      <li class="${ST.counts.online ? 'done' : ''}"><span class="ic">${ST.counts.online ? '✓' : '4'}</span><span>${ST.counts.online} friend device${ST.counts.online === 1 ? '' : 's'} connected</span></li>`;
    const hs = $('#hoststeps'); if (hs.dataset.html !== html) { hs.dataset.html = html; hs.innerHTML = html; }
    return;
  }
  let nm = WK.name; if (!nm) { try { nm = localStorage.getItem('qm_name') || ''; } catch (e) {} }
  set('#me', nm || (id && id.confidence === 'exact' ? id.label : 'This device')); set('#awake', WK.awake);
  const sh = stepsHTML(), st = $('#steps'); if (st.dataset.html !== sh) { st.dataset.html = sh; st.innerHTML = sh; }
  set('#nowline', WK.started && !ready && !(WK.partial && WK.phase === 'load') ? WK.now : '');   // a stop is explained in Scout's bubble
  const fix = $('#identfix'); fix.href = '/probe' + (t ? '?token=' + encodeURIComponent(t) : ''); show(fix, !!id && id.confidence !== 'confirmed');
  show($('#joinbtn'), !WK.started && !!t); show($('#wl-cost'), !WK.started && !!t);
  show($('#wl-card'), WK.started || !t);
  show($('#wl-look'), !WK.started); set('#wl-look', t ? 'Not now, just look around' : 'Look around first');
  $('#wl-look').className = t ? 'link' : 'btn alt';
  show($('#wl-go'), ready); show($('#wl-bg'), WK.started && !ready && !err);
  $('#wl-gears').classList.toggle('on', WK.started && !ready && !err);
  show($('#wl-gears'), WK.started && !ready && !err);
  set('#log', WK.lines.slice(-40).join('\n') || 'idle');

}
window.renameDev = () => {
  const b = $('#renamebox'); if (!b) return;
  b.innerHTML = '<form class="row" id="renameform" style="margin-top:8px"><input id="rename-in" aria-label="Device name" placeholder="e.g. Butch’s iPad" style="flex:1;border:2px solid var(--ink);border-radius:10px;padding:6px 8px"><button class="btn small" type="submit">Save</button></form>';
  const inp = $('#rename-in'); try { inp.value = localStorage.getItem('qm_name') || ''; } catch (e) {} inp.focus();
  $('#renameform').onsubmit = (ev) => { ev.preventDefault(); const v = inp.value.trim().slice(0, 32); if (!v) return;
    try { localStorage.setItem('qm_name', v); } catch (e) {} if (WK.started && !isOnline()) selfReload(); else { $('#renamebox').innerHTML = ''; paintWelcome(); } };
};
window.finishWelcome = () => {
  clearTimeout(cheer.h); store.set('ndc_seen', true); go('home');
  // 12-02: right after contributing, once: keep the page open (then the usual first tip)
  if (WK.started && !store.get('ndc_tab_tip', false)) { store.set('ndc_tab_tip', true); setTimeout(() => clip(keepOpenTip(), 'happy', 11000, true), 600); }
  else if (!store.get('ndc_greeted', false)) { store.set('ndc_greeted', true); setTimeout(() => clip(TIPS[0], 'happy', 9000), 600); }
};
// ---- map --------------------------------------------------------------------------------
const SPOTS = { 'na-west': [170, 135], 'na-east': [292, 205], 'sa': [292, 370], 'europe': [500, 115], 'africa': [520, 260], 'asia': [720, 150], 'oceania': [840, 360] };
function paintMap() {
  const box = $('#mapbox'); if (!box || VIEW !== 'map') return;
  if (!ST) { box.innerHTML = '<div class="card">Can’t reach the network right now.</div>'; return; }
  const regs = ST.regions || [];
  let marks = '', trail = '', rows = '';
  const placed = regs.map((r, i) => ({ r, xy: SPOTS[r.spot] || [430 + i * 40, 455] }));
  placed.forEach(({ r, xy }, i) => {
    const [x, y] = xy;
    marks += `<g aria-hidden="true"><circle class="camp-ring" cx="${x}" cy="${y}" r="14" style="animation-delay:${i * .4}s"/>` +
      `<path d="M${x - 16} ${y + 10} L${x} ${y - 16} L${x + 16} ${y + 10} Z" fill="${r.you ? '#f47a27' : '#2d7b4c'}" stroke="#202020" stroke-width="3" stroke-linejoin="round"/>` +
      `<path d="M${x - 4} ${y + 10} L${x} ${y} L${x + 4} ${y + 10} Z" fill="#202020"/>` +
      `<text x="${x}" y="${y + 30}" text-anchor="middle" font-family="Rockwell, Georgia, serif" font-weight="800" font-size="15" fill="#202020" style="stroke:var(--cream)" stroke-width="4" paint-order="stroke">${esc(r.name)}${r.you ? ' (you)' : ''}</text></g>`;
    rows += `<tr><td>${esc(r.name)}${r.you ? ' <span class="tag on">you</span>' : ''}${SPOTS[r.spot] ? '' : ' <span class="note">(area not set)</span>'}</td><td>${esc(r.online)}</td><td>${esc(r.available)}</td><td>${esc(r.active)}</td></tr>`;
  });
  if (ST.demo && placed.length > 1) trail = `<path class="trail" d="${placed.map(({ xy }, i) => (i ? 'L' : 'M') + xy[0] + ' ' + xy[1]).join(' ')}"/>`;
  const s = ST.since || {};
  const html = `<svg class="map" viewBox="0 0 1000 500" role="img" aria-label="Map of where friends are helping; the table below lists the same numbers">
    ${[100, 200, 300, 400].map((y) => `<line class="grid" x1="0" y1="${y}" x2="1000" y2="${y}"/>`).join('')}
    ${[200, 400, 600, 800].map((x) => `<line class="grid" x1="${x}" y1="0" x2="${x}" y2="500"/>`).join('')}
    <path class="land" d="M120,90 C180,58 300,60 335,108 C352,150 300,170 292,210 C282,250 242,262 222,300 C206,280 190,250 160,232 C118,202 88,150 120,90 Z"/>
    <path class="land" d="M262,302 C302,300 334,332 322,382 C312,430 282,472 266,470 C254,430 240,382 246,340 Z"/>
    <path class="land" d="M452,88 C492,68 542,78 552,110 C542,140 502,152 472,142 C450,132 440,110 452,88 Z"/>
    <path class="land" d="M472,170 C532,160 582,190 582,240 C582,300 542,360 516,382 C490,342 470,300 460,250 C450,210 450,180 472,170 Z"/>
    <path class="land" d="M562,80 C652,50 802,60 882,100 C902,140 852,172 822,200 C782,232 722,222 682,242 C642,252 602,212 582,172 C562,142 546,110 562,80 Z"/>
    <path class="land" d="M792,330 C832,310 882,320 892,350 C897,380 862,402 822,396 C792,390 776,356 792,330 Z"/>
    <g transform="translate(935 430)" aria-hidden="true"><circle r="34" style="fill:var(--cream)" stroke="#202020" stroke-width="3"/>
      <path d="M0 -28 L7 0 L0 28 L-7 0 Z" fill="#f47a27" stroke="#202020" stroke-width="2"/><text y="-36" text-anchor="middle" font-weight="900" font-size="14">N</text></g>
    ${trail}${marks}</svg>
    <table class="regions"><caption class="sr">Regions</caption><thead><tr><th>Region</th><th>Online</th><th>Available</th><th>Computing</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">Regions are coarse areas, never a home address. Counts under 3 show as “fewer than 3” so no single household stands out.
      Lines between regions appear only when real links exist.</p>
    <div class="badges">${s.crew_jobs ? `<span class="badge">🏕 Crew solved ${s.crew_jobs} job${s.crew_jobs === 1 ? '' : 's'}</span>` : ''}
      ${s.crew_words ? `<span class="badge">✍ ${s.crew_words} words from the crew</span>` : ''}
      ${s.scout_jobs ? `<span class="badge">🦊 Scout answered ${s.scout_jobs}</span>` : ''}
      ${s.crew_jobs || s.scout_jobs ? '<span class="note" style="align-self:center">since the host started</span>' : ''}</div>`;
  if (box.dataset.html !== html) { box.dataset.html = html; box.innerHTML = html; }
}
// ---- gear ---------------------------------------------------------------------------------
function scoutWhere() {
  // 12-01 (Butch: "word salad, most read as notes"): one plain line
  if (LOCAL.state === 'ready') return 'On this device: your quick answers never leave it.';
  if (LOCAL.state === 'loading') return 'Getting onto this device' + (LOCAL.pct ? ` (${LOCAL.pct}%)` : '') + '. Until then it answers from the network.';
  return 'Answers from the network (this device can’t run it).';
}
// ---- pick the crew's model (11-29, Butch): the live one first; bigger open models unlock as the
// network grows. Sizes are approximate 4-bit downloads (what a crew must hold between its devices).
const CREW_MODELS = [
  { id: 'qwen3-30b', name: 'Qwen3 30B', by: 'Alibaba Qwen', gb: 17, live: true,
    good: 'Fast, capable all-rounder: everyday questions, writing, planning, summaries, Deep Briefs.',
    how: 'A mixture of experts: 30 billion parameters, about 3 billion active per word, so it runs well on two home computers.' },
  { id: 'gpt-oss-120b', name: 'gpt-oss 120B', by: 'OpenAI (open weights)', gb: 65,
    good: 'Strong reasoning and step-by-step problem solving; good with tools and structured answers.',
    how: 'OpenAI’s open-weight model: about 117 billion parameters, ~5 billion active per word.' },
  { id: 'qwen3-235b', name: 'Qwen3 235B', by: 'Alibaba Qwen', gb: 125,
    good: 'Frontier-class general model: harder reasoning, long documents, many languages, careful writing.',
    how: '235 billion parameters, ~22 billion active per word. The crew’s first big goal.' },
  { id: 'glm-4.5', name: 'GLM-4.5', by: 'Zhipu AI', gb: 190,
    good: 'Agent-style work: multi-step tasks, tool use, coding help and long plans.',
    how: '355 billion parameters, ~32 billion active per word.' },
  { id: 'qwen3-coder-480b', name: 'Qwen3 Coder 480B', by: 'Alibaba Qwen', gb: 260,
    good: 'Code: writing, fixing and explaining programs across whole projects.',
    how: '480 billion parameters, ~35 billion active per word, trained for coding.' },
  { id: 'deepseek-v3', name: 'DeepSeek V3.1', by: 'DeepSeek', gb: 370,
    good: 'Top-tier reasoning, math and code; thinks step by step when asked.',
    how: '671 billion parameters, ~37 billion active per word.' },
  { id: 'kimi-k2', name: 'Kimi K2', by: 'Moonshot AI', gb: 560,
    good: 'Long, agentic tasks and coding; strong at following complex instructions.',
    how: 'About 1 trillion parameters, ~32 billion active per word: the biggest on this list.' },
];
let NET_GB = null;
async function openModels() {
  $('#models-back').hidden = false; $('#models-pop').hidden = false;
  paintModels();
  try { const r = await (await fetch('/crews', { cache: 'no-store' })).json(); NET_GB = (r.crews || []).reduce((a, c) => a + (c.mem_mb || 0), 0) / 1024; } catch (e) {}
  paintModels();
}
window.openModels = openModels;
window.closeModels = () => { $('#models-back').hidden = true; $('#models-pop').hidden = true; };
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('#models-pop').hidden) closeModels(); });
function paintModels() {
  const net = NET_GB;
  $('#models-sub').textContent = net == null ? 'Bigger open models unlock as more friends join.'
    : net < 1 ? 'No devices are online right now. Each friend who joins adds their device’s memory. Tap a model to read about it.'
    : `The network can hold about ${Math.round(net)} GB of model right now. Each friend who joins adds their device’s memory. Tap a model to read about it.`;
  const rows = CREW_MODELS.map((m) => {
    const pct = net == null ? 0 : Math.min(100, Math.round(100 * net / m.gb));
    const need = net == null ? '' : m.live ? '' : `${Math.round(net)} of ~${m.gb} GB`;
    return `<div class="mrow${m.live ? '' : ' locked'}" onclick="this.classList.toggle('open')">
      <div class="top"><b>${m.live ? '✅' : '🔒'} ${esc(m.name)}</b><span class="note">${esc(m.by)}</span>
        <span class="tag ${m.live ? 'on' : 'wait'}">${m.live ? 'running now' : 'unlocks when more contributors join'}</span></div>
      <div class="more"><b>Good for:</b> ${esc(m.good)}<br><span class="note">${esc(m.how)}</span>
        ${m.live ? '' : `<div class="mbar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>
        <div class="note">Network memory: ${need || 'checking…'} needed (an estimate: the 4-bit model split across devices)</div>
        <div class="row" style="margin-top:8px"><button class="btn small" onclick="event.stopPropagation(); shareInvite()">Invite friends to unlock it</button></div>`}</div></div>`;
  }).join('');
  $('#models-list').innerHTML = rows;
}

// ---- friends & rewards (11-29, Butch: achievements, a leaderboard for most contribution, and a
// reason to share with friends). Counts come from the hosts that ran the work, never the device.
const FOX_ADJ = ['Swift', 'Quiet', 'Clever', 'Brave', 'Sunny', 'Misty', 'Rusty', 'Lucky', 'Nimble', 'Cozy', 'Bold', 'Merry'];
function foxName(dev) { let h = 0; for (const ch of String(dev)) h = (h * 31 + ch.charCodeAt(0)) >>> 0; return `${FOX_ADJ[h % FOX_ADJ.length]} Fox ${1000 + (h >>> 8) % 9000}`; }
const ACHIEVEMENTS = [
  ['first', '🌱 First help', 'helped the crew write its first words', (st) => st.words > 0],
  ['k1', '✍️ 1,000 words', 'helped write 1,000 words', (st) => st.words >= 1000],
  ['k10', '📚 10,000 words', 'helped write 10,000 words', (st) => st.words >= 10000],
  ['k100', '🏔️ 100,000 words', 'helped write 100,000 words', (st) => st.words >= 100000],
  ['f1', '🤝 Brought a friend', 'a friend joined with your invite link', (st) => st.friends >= 1],
  ['f5', '🏕️ Brought 5 friends', 'five friends joined with your invite link', (st) => st.friends >= 5],
  ['fast', '⚡ Fast lane', 'this device is one of the fast ones', () => { try { const p = JSON.parse(localStorage.getItem('qm_probe') || 'null'); return !!(p && p.ms_per_layer > 0 && p.ms_per_layer <= 4); } catch (e) { return false; } }],
];
let REWARDS = { at: 0, stats: null, board: null, busy: false };
async function loadRewards(force) {
  const dev = devId(); if (!dev || REWARDS.busy || (!force && Date.now() - REWARDS.at < 30000)) return;
  REWARDS.busy = true;
  try {
    const [st, lb] = await Promise.all([fetch('/stats?dev=' + encodeURIComponent(dev), { cache: 'no-store' }).then((r) => r.json()),
                                        fetch('/leaderboard?dev=' + encodeURIComponent(dev), { cache: 'no-store' }).then((r) => r.json())]);
    REWARDS = { at: Date.now(), stats: st, board: lb, busy: false };
    // a note when something new unlocks
    const had = new Set(store.get('ndc_ach', []));
    const now = ACHIEVEMENTS.filter(([, , , ok]) => ok({ words: st.words || 0, friends: st.friends || 0 })).map(([k]) => k);
    const fresh = now.filter((k) => !had.has(k));
    if (fresh.length && had.size + fresh.length > 0) { const a = ACHIEVEMENTS.find(([k]) => k === fresh[0]); if (had.size || fresh.length) clip(`Achievement unlocked: ${a[1]} (${a[2]})`, 'complete', 7000); }
    store.set('ndc_ach', now);
  } catch (e) { REWARDS.busy = false; }
  if (VIEW === 'gear') paintRewards(true);
}
function inviteLink() { return location.origin + '/?token=' + encodeURIComponent(token()) + '&ref=' + encodeURIComponent(devId()); }
window.shareInvite = async () => {
  const url = inviteLink();
  try { if (navigator.share) { await navigator.share({ title: 'No Data Centers, Just Friends', text: 'Lend your device to a crew of friends running AI, no data center. Join me:', url }); return; } } catch (e) { return; }
  try { await navigator.clipboard.writeText(url); clip('Invite link copied. Send it to a friend!', 'complete', 5000); } catch (e) { prompt('Copy your invite link:', url); }
};
window.copyInvite = async () => { try { await navigator.clipboard.writeText(inviteLink()); clip('Invite link copied.', 'complete', 4000); } catch (e) {} };
window.saveNick = async () => {
  const v = ($('#nick-in') || {}).value || '';
  try { const r = await (await fetch('/profile', { method: 'POST', body: JSON.stringify({ dev: devId(), nick: v }) })).json(); clip(r.nick ? `You’re ${r.nick} on the leaderboard.` : 'Back to your fox name.', 'complete', 4000); } catch (e) {}
  loadRewards(true);
};
const GEAR_OPEN = new Set();   // which folded parts are open (kept across repaints)
window.gearFold = (el, k) => { if (el.open) GEAR_OPEN.add(k); else GEAR_OPEN.delete(k); };
const isOpen = (k) => GEAR_OPEN.has(k) ? ' open' : '';
function paintRewards(fromLoad) {
  const box = $('#gear-rewards'); if (!box) return;
  if (!fromLoad) loadRewards(false);
  const dev = devId();
  if (!dev) { box.innerHTML = ''; return; }
  const st = REWARDS.stats || { words: 0, friends: 0 }, lb = REWARDS.board;
  const name = (st.nick || foxName(dev));
  const got = ACHIEVEMENTS.map(([k, label, why, ok]) => `<span class="chip${ok({ words: st.words || 0, friends: st.friends || 0 }) ? ' picked' : ''}" title="${esc(why)}">${esc(label)}</span>`).join(' ');
  const rows = lb && lb.top ? lb.top.slice(0, 10).map((r) => `<div class="lbrow${r.you ? ' you' : ''}"><span>${r.rank}.</span><b>${esc(r.nick)}${r.you ? ' (you)' : ''}</b><span>${r.words.toLocaleString()} words${r.friends ? ' · ' + r.friends + ' friend' + (r.friends === 1 ? '' : 's') : ''}</span></div>`).join('') : '';
  const mine = lb && lb.your_rank && !(lb.top || []).slice(0, 10).some((r) => r.you) ? `<div class="lbrow you"><span>${lb.your_rank}.</span><b>${esc(name)} (you)</b><span>${(st.words || 0).toLocaleString()} words</span></div>` : '';
  const html = `<div class="card" style="margin-bottom:14px"><b>Friends</b>
    <div class="note">You’ve helped write <b>${(st.words || 0).toLocaleString()}</b> words${st.friends ? ` and brought <b>${st.friends}</b> friend${st.friends === 1 ? '' : 's'}` : ''}. Every friend makes the crew faster.</div>
    <div class="row" style="margin-top:10px;flex-wrap:wrap"><button class="btn small" onclick="shareInvite()">Invite a friend</button></div>
    <details class="fold" style="margin-top:12px"${isOpen('rw')} ontoggle="gearFold(this,'rw')"><summary class="note">Leaderboard &amp; achievements</summary><div class="inner">
      <div class="chips">${got}</div>
      <div class="lb" style="margin-top:10px">${rows || '<div class="note">No one yet: press Contribute and be first.</div>'}${mine}</div>
      <div class="row" style="margin-top:10px;align-items:center;flex-wrap:wrap"><span class="note">Your name:</span>
        <input id="nick-in" maxlength="24" value="${esc(st.nick || '')}" placeholder="${esc(foxName(dev))}" aria-label="Your name on the leaderboard" style="flex:1;min-width:140px">
        <button class="btn alt small" onclick="saveNick()">Save</button><button class="btn alt small" onclick="copyInvite()">Copy invite link</button></div></div></details></div>`;
  if (box.dataset.html !== html && document.activeElement !== $('#nick-in')) { box.dataset.html = html; box.innerHTML = html; }
}
function paintGear() {
  const box = $('#gearbox'); if (!box || VIEW !== 'gear') return;
  if (!ST) { box.innerHTML = '<div class="card">Can’t reach the network right now.</div>'; return; }
  if (!$('#gear-mine')) box.innerHTML = '';
  const me = ST.me || {};
  const tagOf = (st) => st === 'serving' ? '<span class="tag on">helping</span>' : st === 'standby' ? '<span class="tag wait">standing by</span>' : '<span class="tag">missing</span>';
  const rowsHtml = (ST.gear || []).map((d) => {
    const what = d.layers ? (d.pool === 'scout' ? 'Scout ' : 'layers ') + d.layers.join('–') : 'no job yet';
    const facts = [d.model || d.kind, d.ms_per_layer && d.ms_per_layer < 1e5 ? d.ms_per_layer + ' ms a layer' : '', d.memory_mb ? (d.memory_mb / 1024).toFixed(1) + ' GB tested' : '',
                   `${d.work || 0} checked piece${d.work === 1 ? '' : 's'}`, d.pool === 'crew+scout' ? 'also serves Scout' : ''].filter(Boolean).map(esc).join(' · ');
    const k = 'd:' + d.name;
    return `<details class="grow${d.this ? ' this' : ''}"${isOpen(k)} ontoggle="gearFold(this,${esc(JSON.stringify(k))})"><summary><b>${esc(d.name)}${d.this ? ' (this one)' : ''}</b><span class="what">${esc(what)}</span>${tagOf(d.state)}</summary><div class="note">${facts}</div></details>`;
  }).join('') + (ST.host_layers ? `<details class="grow"><summary><b>Host</b><span class="what">${ST.host_layers} layers</span><span class="tag on">helping</span></summary><div class="note">Coordinates the crew and carries its last layers.</div></details>` : '');
  const mine = WK.started ? `<div class="card" style="margin-bottom:14px"><b>This device</b> <span class="tag ${isOnline() ? 'on' : WK.cls === 'err' ? '' : 'wait'}">${isOnline() ? 'helping' : WK.cls === 'err' ? 'problem' : 'joining'}</span>
      <div class="note">${esc(WK.now)}</div><div class="row" style="margin-top:8px"><button class="btn alt small" onclick="go('welcome')">Details</button><button class="btn alt small" id="stop-help" onclick="stopHelping()">Stop helping</button></div></div>` : '';
  // desktop Chrome only: move saved layers between this site and another address (load BEFORE Contribute)
  const moveLayers = window.showDirectoryPicker ? `<div style="margin-top:14px"><b>Saved layers</b> <div class="note">Moving between addresses on this computer? Save them to a folder, then load them on the other before Contribute.</div><div class="row" style="margin-top:8px;flex-wrap:wrap"><button class="btn alt small" onclick="exportSaved()">Save to a folder</button><button class="btn alt small" onclick="importSaved()">Load from a folder</button><button class="btn alt small" id="clear-saved" onclick="clearSaved()">Remove saved layers</button></div>${MOVE_MSG ? `<div class="note" style="margin-top:8px"><b>${esc(MOVE_MSG)}</b></div>` : ''}</div>`
    : `<div style="margin-top:14px"><button class="btn alt small" id="clear-saved" onclick="clearSaved()">Remove saved layers</button></div>`;
  // two parts, each redrawn only when it changes: the joining device's card
  // updates with every engine line; the rest (settings buttons) must stay put
  if (!$('#gear-mine')) box.innerHTML = '<div id="gear-mine"></div><div id="gear-rest-top"></div><div id="gear-rewards"></div><div id="gear-rest"></div>';
  paintRewards();
  const gm = $('#gear-mine'); if (gm.dataset.html !== mine) { gm.dataset.html = mine; gm.innerHTML = mine; }
  // can't use the crew yet (or not contributing): say so at the top, with the one button
  const top = (!me.eligible || !(me.host || WK.started)) ? `<div class="card" style="margin-bottom:14px"><b>${me.eligible ? 'You can use the crew' : 'You can’t use the crew yet'}</b>
      <div class="note">${esc(me.why || '')}</div>
      ${me.host || WK.started ? '' : '<button class="btn green" id="gear-join" style="margin-top:10px" onclick="go(\'welcome\')">' + (me.eligible ? 'Contribute this device again' : 'Join the crew') + '</button>'}</div>` : '';
  const gt = $('#gear-rest-top'); if (gt.dataset.html !== top) { gt.dataset.html = top; gt.innerHTML = top; }
  const html = `<div class="card" style="margin-bottom:14px"><b>Your crew</b> <span class="note">${ST.crew.available ? 'ready' : 'getting ready'} · tap a device for details</span>
      <div class="glist">${rowsHtml || '<div class="note">No devices in the crew yet.</div>'}</div></div>
    <div class="card" style="margin-bottom:14px"><b>Models</b>
      <div class="note"><b>Scout</b>, quick answers: <span id="scout-where">${esc(scoutWhere())}</span></div>
      <div class="note"><b>The crew</b>, big answers: ${esc(String(ST.crew.model || '').replace(/-A3B.*$/, '').replace('Qwen3-', 'Qwen3 '))}</div></div>
    <details class="card fold"${isOpen('set')} ontoggle="gearFold(this,'set')"><summary>Settings</summary><div class="inner">
      <div class="row" style="flex-wrap:wrap"><button class="btn alt small" id="set-theme" onclick="toggleTheme()"></button><button class="btn alt small" id="set-motion" onclick="toggleCalm()"></button><button class="btn alt small" id="set-quotes" onclick="toggleQuotes()"></button></div>
      <div style="margin-top:12px"><b>Background</b>
        <div class="row" id="bg-pick" style="flex-wrap:wrap;gap:8px;margin-top:6px">
          ${[['cream', 'Cream', '#fff1d4'], ['sage', 'Sage', '#e4efdc'], ['mint', 'Mint', '#dcf2e8'], ['sky', 'Sky', '#e0eef7'], ['fog', 'Fog', '#ebede7']]
            .map(([k, n, c]) => `<button class="chip" data-bg="${k}" onclick="setBg('${k}')" aria-pressed="false"><span style="display:inline-block;width:14px;height:14px;border-radius:50%;border:2px solid var(--ink);background:${c};vertical-align:-2px;margin-right:6px"></span>${n}</button>`).join('')}
        </div></div>
${moveLayers}</div></details>
    <div class="gear-foot"><a href="/about">How it works →</a>${DONATE_URL ? ` · <a href="${esc(DONATE_URL)}" target="_blank" rel="noopener">☕ Buy the crew a coffee</a>` : ''}</div>`;
  const rest = $('#gear-rest');
  if (rest.dataset.html === html) return;   // unchanged: keep the buttons under the user's finger
  rest.dataset.html = html; rest.innerHTML = html;
  applyLook(); paintEffort();
}
// ---- boot ---------------------------------------------------------------------------------
(async () => {
  wireComposer();
  $('#clip-x').onclick = () => { $('#clip-b').hidden = true; $('#clippy').classList.remove('talking'); };
  $('#clip-fox').onclick = clipTap;
  await refresh();
  identifyMe();
  if (store.get('ndc_joined', false) && token() && !(ST && ST.me && ST.me.host)) joinCrew(true);   // returning device: rejoin quietly
  idleQuote();   // Scout shares a quote now and then while nobody is doing anything
  const first = !store.get('ndc_seen', false);
  if (location.pathname === '/worker' || (first && !location.hash)) location.hash = 'welcome';
  route();
  for (const c of Object.values(DB.chats)) for (const m of c.msgs) {
    if (m.local && (m.status === 'queued' || m.status === 'processing')) { m.status = 'failed'; m.error = 'The page reloaded while Scout was answering on this device.'; }
    else if (m.job && (m.status === 'queued' || m.status === 'processing')) poll(c, m);
  }
})();
"""

APP_PAGE = (r"""<!doctype html>
<html lang="en" data-theme="frontier" data-bg="mint"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="theme-color" content="#dcf2e8">
<link rel="icon" type="image/png" sizes="32x32" href="/static/fox/icon-32.png"><link rel="apple-touch-icon" href="/static/fox/icon-180.png"><meta property="og:type" content="website"><meta property="og:site_name" content="No Data Centers, Just Friends"><meta property="og:title" content="No Data Centers, Just Friends"><meta property="og:description" content="Crowd-computed AI, as capable as it’s cute. Old phones and computers, pooled with friends."><meta property="og:image" content="https://nodatacentersjustfriends.com/static/fox/share.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta name="twitter:card" content="summary_large_image"><meta name="description" content="Crowd-computed AI, as capable as it’s cute. Old phones and computers, pooled with friends."><title>No Data Centers, Just Friends</title><script>/* 12-02 (Butch: an iPad on iOS 12 showed nothing): browsers too old for the site's code get a plain note instead of a broken page; this check is old-style JavaScript on purpose */(function(){var ok=true;try{new Function('var a={};a?.b;a.c??=1;a.d||=2;return class{}')();}catch(e){ok=false;}if(typeof Promise==='undefined'||typeof fetch==='undefined'||typeof WebAssembly==='undefined')ok=false;if(!ok){document.addEventListener('DOMContentLoaded',function(){document.body.innerHTML='<div style="font:18px/1.5 -apple-system,Segoe UI,sans-serif;max-width:520px;margin:12vh auto;padding:0 20px;color:#202020"><h2 style="margin:0 0 10px">This browser is too old for the crew</h2><p>The site needs iOS or iPadOS 15 or newer, or a recent Chrome, Edge, Firefox or Safari. Thanks for stopping by, and try it from a newer phone or computer.</p></div>';});}})();</script><style>""" + CSS + r"""</style><script src="/static/marked.js"></script></head>
<body>
<header class="top"><div class="demo" style="display:none">DEMO DATA — devices, regions, answers and counts on this page are made up</div><div class="wrap">
  <button class="menu-btn" id="menu-btn" onclick="openDrawer()" aria-label="Chats and projects" aria-controls="drawer" aria-expanded="false"><i></i><i></i><i></i></button>
  <div class="brand"><button class="mark" id="home-btn" onclick="go('home')" aria-label="Home">No Data Centers,</button>
  <div class="brand2"><button class="mark" onclick="go('home')" tabindex="-1" aria-hidden="true"><b>Just Friends</b></button>
  <button class="why-btn" id="why-btn" onclick="toggleWhy()" aria-expanded="false" aria-controls="why-pop">why?</button></div></div>
  <div class="spacer"></div>
  <span class="pulse" id="pulse" aria-live="polite" role="button" tabindex="0" title="See the devices in the crew" onclick="go('gear')" onkeydown="if(event.key==='Enter')go('gear')"><i></i>…</span>
  <nav class="tabs" aria-label="Sections">
    <button data-tab="home" onclick="go('home')" aria-selected="true">Home</button>
    <button data-tab="chats" onclick="go('chats')" aria-selected="false">Chats</button>
    <button data-tab="map" onclick="go('map')" aria-selected="false">Map</button>
    <button data-tab="gear" onclick="go('gear')" aria-selected="false">Gear</button>
  </nav>
</div></header>
<button id="setup-strip" hidden onclick="go('welcome')" aria-live="polite"><svg class="gearspin on" viewBox="0 0 64 44" aria-hidden="true"><g class="g1"><path d="M22 4l3 0 1 5 4 2 4-3 2 2-3 4 2 4 5 1 0 3-5 1-2 4 3 4-2 2-4-3-4 2-1 5-3 0-1-5-4-2-4 3-2-2 3-4-2-4-5-1 0-3 5-1 2-4-3-4 2-2 4 3 4-2z"/><circle cx="23.5" cy="20.5" r="5"/></g><g class="g2"><path d="M47 18l2 0 1 3 2 1 3-2 1 1-2 3 1 2 3 1 0 2-3 1-1 2 2 3-1 1-3-2-2 1-1 3-2 0-1-3-2-1-3 2-1-1 2-3-1-2-3-1 0-2 3-1 1-2-2-3 1-1 3 2 2-1z"/><circle cx="48" cy="30" r="3.4"/></g></svg><span id="strip-t"></span><span class="strip-more">details</span><i id="strip-bar"></i></button>
<div id="mode-back" hidden onclick="closeMode(false)"></div>
<div id="mode-pop" role="dialog" aria-labelledby="mode-h" hidden>
  <h3 id="mode-h">Switch to a normal answer?</h3>
  <p>A normal answer is written one word after another by the whole crew. Nothing runs side by side, so a big question takes longer and covers less.</p>
  <p>Deep Brief splits your question into parts the crew answers at the same time, then writes one brief, so you get more in about the same time.</p>
  <div class="row" style="flex-wrap:wrap"><button class="btn alt small" onclick="closeMode(true)">Use normal answers</button><button class="btn small" onclick="closeMode(false)">Keep Deep Brief</button></div>
</div>
<div id="models-back" hidden onclick="closeModels()"></div>
<div id="models-pop" role="dialog" aria-labelledby="models-h" hidden><button class="x" onclick="closeModels()" aria-label="Close">×</button>
  <h3 id="models-h">Pick the crew’s model</h3><div class="note" id="models-sub"></div><div id="models-list"></div></div>
<div id="why-pop" role="dialog" aria-labelledby="why-h" hidden><button class="x" onclick="toggleWhy(false)" aria-label="Close">×</button>
  <h3 id="why-h">Why this exists</h3>
  <ul>
    <li><b>AI shouldn’t need giant data centers.</b> They take enormous power, water and land, and they put a handful of companies in charge of who gets AI.</li>
    <li><b>Our devices sit idle most of the day.</b> Pooled together, friends’ phones and computers can run real AI models.</li>
    <li><b>You pay by helping, not with money or your data.</b> Your device lends a hand while this page is open. No subscription, no ads.</li>
    <li><b>Your chats stay on your device.</b> A question passes through friends’ devices only while it’s being answered.</li>
    <li><b>Nobody owns it.</b> Any device can help, and the network finds the fastest friends nearby.</li>
    <li><b>Why the wait sometimes:</b> big jobs take turns on friends’ devices. While you wait, Scout helps you shape a better question.</li>
  </ul><p style="margin:10px 0 0"><a href="/about" style="font-weight:800;color:var(--ink)">How it works, who can see what, and where it stands →</a></p></div>
<div id="drawer-back" hidden onclick="closeDrawer()"></div>
<aside id="drawer" aria-label="Chats and projects" hidden><div class="dhead"><b>Your chats</b><button class="x" onclick="closeDrawer()" aria-label="Close">×</button></div>
  <div class="row"><button class="btn small" onclick="go('chat/' + newChat().id)">+ New chat</button><button class="btn alt small" onclick="go('chats'); setTimeout(() => startNewProject(), 50)">+ New project</button></div>
  <div id="drawerbox"></div></aside>
<div id="toast" role="status" aria-live="polite"></div>
<div id="undo" role="status" aria-live="polite" hidden><span></span><button type="button" onclick="undoDelete()">Undo</button></div>
<main class="view wrap" id="v-welcome" hidden><div id="welcomebox"></div></main>
<main class="view wrap" id="v-home" hidden>
  <a class="decen" href="/about"><b>DECENTRALIZED AI</b><span>run by friends’ devices, not data centers · how it works →</span></a>
  <div id="homejoinbox"></div>
  <section class="hero"><img class="fox" id="hero-fox" src="/static/fox/hero_1.webp" alt="Scout the fox tipping his hat">
    <div class="say big"><h1 id="home-h1">Hey friend! What do you want to do today?</h1>
      <p id="home-p">Type it below. Quick questions I answer myself; bigger ones go to the crew, friends’ devices working together. Flip on Deep for a full brief.</p></div></section>
  <div id="crewcard" class="crewcard" role="status" aria-live="polite" hidden></div>
  <button class="modelbtn" id="model-btn" type="button" onclick="openModels()" aria-haspopup="dialog">Crew model: <b>Qwen3 30B</b> <span>· see what unlocks next ▾</span></button>
  <div id="homebox"></div>
</main>
<main class="view wrap" id="v-chats" hidden>
  <div class="pagehead"><img class="fox anim-idle" src="/static/fox/map.webp" alt="Scout reading a map"><div>
    <h2>Chats and projects</h2><div class="note">Saved on this device only.</div></div></div>
  <div id="chatsbox"></div>
</main>
<main class="view wrap" id="v-chat" hidden>
  <div class="chathead"><button class="btn alt small" id="back-home" onclick="go('home')">← Home</button>
    <h2 id="chat-title"></h2><span class="tag" id="chat-proj"></span>
    <button class="btn alt small" id="chat-new" onclick="go('chat/' + newChat(CUR && CUR.project).id)">+ New chat</button></div>
  <div id="chat-empty" class="say" style="margin:18px 0 0 14px">What do you want to do? Ask anything. For big jobs I’ll help you build the prompt for the crew.</div>
  <div id="thread" aria-live="polite"></div>
</main>
<main class="view wrap" id="v-map" hidden>
  <div class="pagehead"><img class="fox anim-idle" src="/static/fox/map.webp" alt="Scout reading a map"><div>
    <h2>The Frontier</h2><div class="note">Where friends are helping right now.</div></div></div>
  <div id="mapbox"></div>
</main>
<main class="view wrap" id="v-gear" hidden>
  <div class="pagehead"><img class="fox anim-idle" src="/static/fox/rally.webp" alt="Scout rallying friends"><div>
    <h2>My gear</h2><div class="note">This device, the crew, and settings.</div></div></div>
  <div id="gearbox"></div>
</main>
<footer class="composer"><div class="wrap">
  <form class="ask" id="ask" autocomplete="off">
    <label class="sr" for="prompt">Message Scout</label>
    <textarea id="prompt" rows="1" placeholder="Tell Scout what you want to do today" enterkeyhint="send"></textarea>
    <div class="deep-grp"><button class="mode-btn" id="mode-btn" type="button" role="switch" onclick="toggleDeep()" aria-checked="true" aria-label="Deep Brief" title="Deep Brief: the crew splits big questions into parts it answers at once"><span class="trk"><i></i></span><span class="lbl">Deep</span></button><button class="deep-more" id="deep-more" type="button" onclick="toggleDeepMenu()" aria-label="Deep Brief options" aria-haspopup="true" aria-expanded="false">▾</button></div>
    <div id="deep-menu" role="menu" hidden><b>Deep Brief effort</b>
      <div class="row"><button class="chip" data-effort="short" onclick="setEffort('short')" aria-pressed="false">Short</button><button class="chip" data-effort="full" onclick="setEffort('full')" aria-pressed="false">Full</button></div>
      <div class="hint">Short comes back sooner. Full writes a longer, more detailed brief.</div></div>
    <button class="stop-btn" id="stop-btn" type="button" onclick="stopAnswer()" aria-label="Stop the answer" title="Stop" hidden><i></i></button>
    <button class="btn" type="submit">Send</button>
  </form>
</div></footer>
<div id="clippy"><div id="clip-b" role="status" aria-live="polite" hidden><span id="clip-t"></span><button id="clip-x" aria-label="Hide Scout's tip">×</button></div>
  <button class="fox" id="clip-fox" aria-label="Scout: tap for a tip"><img id="clip-img" src="/static/fox/front.webp" alt=""></button></div>
<script>""" + JS + r"""</script></body></html>""")


# ---------------------------------------------------------------------------
# /probe: what is this device? Open it on each phone/tablet/computer. Nothing
# downloads; the memory test is optional and stops at the identity's ceiling.
# Saving ("this is my iPad Air M2") teaches the host this signature.
PROBE_PAGE = (r"""<!doctype html>
<html lang="en" data-theme="frontier" data-bg="mint"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Device check — No Data Centers, Just Friends</title><style>""" + CSS + r"""
.facts { width: 100%; border-collapse: collapse; font-size: 14px; margin-top: 8px; }
.facts td { padding: 5px 4px; border-bottom: 2px dashed rgba(32,32,32,.15); vertical-align: top; }
.facts td:first-child { font-weight: 700; white-space: nowrap; width: 38%; }
</style></head><body>
<header class="top"><div class="wrap"><a class="mark" href="/" style="text-decoration:none;color:inherit">No Data Centers,<br><b>Just Friends</b></a></div></header>
<main class="wrap" style="padding-bottom:60px">
  <section class="hero"><img class="fox anim-think" id="pfox" src="/static/fox/thinking.webp" alt="Scout the fox">
    <div class="say big"><h1 id="ph1">Let me take a look at this device…</h1><p id="pp">Nothing downloads. This only reads what the browser tells me and times a tiny job on the graphics chip.</p></div></section>
  <div class="card"><b>What I can see</b><table class="facts" id="facts"><tr><td>Reading…</td><td></td></tr></table></div>
  <div class="card" style="margin-top:14px"><b>Memory test (optional)</b>
    <p class="note" id="memnote">Reserves graphics memory in small steps up to a careful first step for this device, then frees it.</p>
    <button class="btn alt" id="memtest">Test memory</button><p class="note" id="memout" aria-live="polite"></p></div>
  <form class="card" id="saveform" style="margin-top:14px"><b>Which device is this really?</b>
    <p class="note" style="margin:4px 0 8px">Tell me once and I’ll recognize this kind of device from now on (e.g. “iPad Air 11-inch (M2)”, “Pixel 8”, “Butch’s gaming PC”).</p>
    <div class="row"><input id="model" aria-label="Device model" style="flex:1;min-width:200px;border:2px solid var(--ink);border-radius:10px;padding:8px 10px;background:var(--white)">
      <button class="btn green" type="submit" id="savebtn">Save</button></div>
    <p class="note" id="saveout" aria-live="polite"></p></form>
  <details class="log" style="margin-top:14px"><summary class="note">Everything the page read (raw)</summary><pre id="raw"></pre></details>
</main>
<script type="module">
import { collectSignature, gpuScore, memorySpike } from '/shader.js';
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const token = new URLSearchParams(location.search).get('token') || (() => { try { return JSON.parse(localStorage.getItem('ndc_token') || '""'); } catch (e) { return ''; } })();
let sig = null, ident = null, mem = null, adapter = null;
function paint() {
  const g = (sig && sig.gpu) || {};
  const rows = [
    ['Looks like', ident ? `${ident.label}` : '…'],
    ['How sure', ident ? ({ exact: 'one match', narrowed: 'one of these', confirmed: 'confirmed by a person', reported: 'from what the browser reports', unknown: 'no match in the table' }[ident.confidence] || ident.confidence) + (ident.how ? ' · ' + ident.how : '') : ''],
    ['Chip (from specs)', ident && ident.chip ? ident.chip : '—'],
    ['Memory', ident && ident.ram_gb ? ident.ram_gb + ' GB' + (ident.confidence === 'reported' ? ' or more (browser’s rounded figure)' : ident.confidence === 'narrowed' ? ' (Apple specs; lowest of the matches)' : ' (Apple specs)') : '—'],
    ['Screen', sig ? `${sig.w} × ${sig.h} points @${sig.dpr}x` : ''],
    ['Graphics (browser)', g.webgpu ? [g.vendor, g.architecture, g.device, g.description].filter(Boolean).join(' · ') || 'WebGPU (no name given)' : 'no WebGPU'],
    ['GPU features', g.features ? g.features.length + ': ' + g.features.join(', ') : '—'],
    ['GPU timing score', sig && sig.gpu_score ? sig.gpu_score + ' (higher is faster)' : '—'],
    ['WebGL renderer', sig ? sig.webgl_renderer || '—' : ''],
    ['Processor cores', sig && sig.cores ? sig.cores : 'not reported'],
    ['Memory hint', sig && sig.memory_gb ? 'at least ' + sig.memory_gb + ' GB (browser’s rounded figure)' : 'not reported (Safari never says)'],
    ['Memory test starts at', ident ? ident.prior_mb + ' MB (a careful start; the network raises it as this device proves itself)' : ''],
    ['Memory held', mem ? `${mem.tested_mb} MB of ${mem.ceiling_mb} (${mem.stop})` : 'not tested yet'],
  ];
  $('#facts').innerHTML = rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('');
  $('#raw').textContent = JSON.stringify({ sig, ident, mem }, null, 1);
}
async function look() {
  try {
    adapter = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) : null;
    sig = await collectSignature(adapter);
    if (adapter) {
      const dev = await adapter.requestDevice();
      try { sig.gpu_score = await gpuScore(dev); } finally { dev.destroy(); }
    }
    const r = await fetch('/device/identify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(sig) });
    ident = await r.json();
    $('#ph1').textContent = ident.confidence === 'exact' || ident.confidence === 'confirmed' ? `This is ${/^[AEIOU]/.test(ident.label) ? 'an' : 'a'} ${ident.label}.`
      : ident.confidence === 'narrowed' ? `This is one of: ${ident.label}.` : `This looks like: ${ident.label}.`;
    $('#pp').textContent = ident.confidence === 'narrowed' ? 'Same screen, different insides. Tell me which one below and I’ll remember.' :
      ident.confidence === 'reported' ? 'I don’t look up Android phones or computers; this is what your browser says about itself.' : 'If that’s wrong, tell me below.';
    $('#pfox').src = '/static/fox/' + (ident.confidence === 'unknown' ? 'surprised' : 'clever') + '.webp'; $('#pfox').className = 'fox anim-idle';
    if (ident.confidence === 'exact' || ident.confidence === 'confirmed') $('#model').value = ident.label;
    $('#memnote').textContent = `Reserves graphics memory in 64 MB steps up to ${ident.prior_mb} MB (a careful first step for this device), then frees it.`;
  } catch (e) { $('#ph1').textContent = 'I couldn’t read this device: ' + e.message; }
  paint();
}
$('#memtest').onclick = async () => {
  if (!adapter) { $('#memout').textContent = 'No WebGPU here, so there is no graphics memory test.'; return; }
  $('#memtest').disabled = true; $('#memout').textContent = 'Testing…';
  const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });   // an adapter makes one device
  const dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize } });
  try { mem = await memorySpike(dev, ident ? ident.prior_mb : 512, (t) => { $('#memout').textContent = t; }); }
  catch (e) { $('#memout').textContent = 'Memory test failed: ' + e.message; }
  finally { dev.destroy(); $('#memtest').disabled = false; }
  paint();
};
$('#saveform').onsubmit = async (ev) => {
  ev.preventDefault();
  const model = $('#model').value.trim(); if (!model || !sig) { $('#model').focus(); return; }
  const r = await fetch('/probe/report', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sig, model, gpu_score: sig.gpu_score, mem, token }) });
  const j = await r.json();
  $('#saveout').textContent = r.ok ? `Saved. Next time this kind of device shows up, I’ll know it’s “${model}”.` : (j.error || 'Could not save.');
  if (r.ok) { ident = j.now; paint(); }
};
look();
</script></body></html>""")
