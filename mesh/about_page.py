"""The site's About page (11-28, Butch: "add a type of the readme onto the site itself").

The README, written for the people who visit: what this is, how it works, who can see what
(plainly: docs/PRIVACY.md), where it honestly stands, how to help. Same look as the app.
Written by scripts/export_page.py to meet/public/about.html, served at /about.
"""
from __future__ import annotations

from .friends_ui import CSS

BODY = r"""
<header class="top"><div class="wrap">
  <a class="mark" href="/" aria-label="Home" style="text-decoration:none;color:inherit">No Data Centers,<br><b>Just Friends</b></a>
  <div class="spacer"></div>
  <a class="btn small" href="/">Open the app</a>
</div></header>
<main class="wrap about">
  <h1>AI on friends’ devices, not in a data center</h1>
  <p class="lead">Open the site, press <b>Contribute</b>, and your browser lends its graphics chip to a
  crew of other people’s devices. Together they run an AI model none of them could hold alone.
  Anyone can ask the crew. Nothing to install: closing the tab stops it.</p>

  <section class="card">
    <h2>How it works</h2>
    <ul>
      <li><b>One big model, split up.</b> The crew’s model (Qwen3 30B today) is cut into 48 layers.
        Each device holds a run of layers, and a question passes from device to device, one word at a time.</li>
      <li><b>Any device can be the host.</b> The host is just a role: whichever capable browser fits best
        coordinates the crew. If it leaves, another takes over by itself.</li>
      <li><b>Each device is tested first.</b> Its memory is filled with real data and every byte is read back,
        so the crew never gives a device more than it can really hold. Speed is measured the same way.</li>
      <li><b>Layers come from the public model.</b> Devices download their layers from Hugging Face and check
        every byte against the model’s checksums, then keep them for next time.</li>
      <li><b>More friends, more crews.</b> When one crew is full, new devices start another copy of the
        model, so more people can be answered at once. Fast devices pool with fast, slow with slow.</li>
      <li><b>Scout, the quick helper.</b> A small model (Qwen3 1.7B) answers quick questions. On a computer
        with room, it runs on your own device. For big jobs, Scout helps you shape the question for the crew.</li>
      <li><b>Phones help too.</b> A phone that can’t hold layers passes files between devices and
        double-checks other devices’ math, so a device that cheats gets caught.</li>
    </ul>
  </section>

  <section class="card">
    <h2>Who can see what</h2>
    <p>Plainly, because it matters:</p>
    <ul>
      <li><b>Your chats are saved only on your device.</b> There is no account and no server copy.</li>
      <li><b>On a computer, your words stay on your device.</b> It turns your question into numbers itself and
        turns the crew’s numbers back into words. The host never sees your text.</li>
      <li><b>The devices in the middle see numbers, not words.</b> But be honest with yourself: researchers have
        shown those numbers can be turned back into much of the original text by someone skilled.
        No known method fully hides a conversation from the devices computing it at home-internet speed.</li>
      <li><b>On a phone,</b> keeping your words on the device is an option (a one-time download of about
        700 MB). Without it, the crew’s host sees your question as text.</li>
      <li><b>For anything sensitive, use a friends-only crew.</b> Make a crew code and share it only with people
        you trust: only their devices compute your conversations.</li>
      <li><b>Your internet address</b> is visible to the devices you connect with, as on any peer-to-peer app.
        If that matters to you, use a VPN.</li>
      <li><b>The meeting point</b> (one Cloudflare service) sees who is connected and how much memory each
        device offers. Never your words.</li>
      <li><b>Links you paste</b> are read by the site so the crew can use the page: the site sees which page you
        linked (not your question).</li>
    </ul>
  </section>

  <section class="card">
    <h2>Where it honestly stands</h2>
    <ul>
      <li><b>Working:</b> the 30B model split across home computers over the public internet (an RTX PC and
        Macs), with answers that match the reference model exactly. One crew writes about 4 to 9 words a second.</li>
      <li><b>Working:</b> hosts moving between browsers, crews recovering when a device or the host drops,
        new code reaching open pages by itself, Scout running on your own device.</li>
      <li><b>Early:</b> it’s an invite-only test with a handful of devices. Expect rough edges, waits while a
        crew loads, and the occasional restart.</li>
      <li><b>Not yet:</b> bigger models (235B), sharing Scout between devices directly, rewards beyond
        “helpers go first in line”, and a meeting point that isn’t a single service.</li>
    </ul>
  </section>

  <section class="card">
    <h2>How to help</h2>
    <ul>
      <li><b>Press Contribute and leave the tab open.</b> Computers with a graphics chip carry layers;
        phones and older devices pass files and check math.</li>
      <li><b>The first time takes a while.</b> Your device downloads its share of the model once and keeps it.</li>
      <li><b>Bring a friend.</b> Every device makes the crew faster or adds another crew.</li>
    </ul>
  </section>
  <p class="note" style="text-align:center;margin:26px 0 40px">No data centers, just friends.</p>
</main>
"""

EXTRA_CSS = """
.about { max-width: 760px; padding-top: 18px; }
.about h1 { font-family: var(--display); font-size: 30px; line-height: 1.15; margin: 10px 0 10px; }
.about .lead { font-size: 18px; line-height: 1.5; margin: 0 0 18px; }
.about .card { margin: 16px 0; padding: 16px 20px; }
.about h2 { font-family: var(--display); font-size: 22px; margin: 0 0 8px; }
.about li { margin: 8px 0; line-height: 1.5; }
"""


def about_page() -> str:
    return ("<!doctype html><html lang=\"en\" data-theme=\"frontier\" data-bg=\"mint\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>How it works · No Data Centers, Just Friends</title>"
            "<meta name=\"description\" content=\"AI on friends' devices, not in a data center: how it works, who can see what, where it stands.\">"
            "<link rel=\"icon\" type=\"image/png\" sizes=\"32x32\" href=\"/static/fox/icon-32.png\">"
            "<style>" + CSS + EXTRA_CSS + "</style></head><body>" + BODY + "</body></html>")
