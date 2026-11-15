// Minimal Chrome DevTools Protocol client: load a URL headlessly, print console
// messages, exceptions and the final status text. No dependencies.
//   node scripts/cdp.mjs http://127.0.0.1:8815/gpu/selftest 30000
const url = process.argv[2];
const waitMs = Number(process.argv[3] || 20000);
const port = Number(process.argv[4] || 9333);

const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const page = list.find((t) => t.type === "page");
if (!page) throw new Error("no page target; is Chrome running with --remote-debugging-port?");

const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
const send = (method, params = {}) =>
  new Promise((resolve) => {
    const mid = ++id;
    pending.set(mid, resolve);
    ws.send(JSON.stringify({ id: mid, method, params }));
  });

ws.addEventListener("message", (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg.result);
    pending.delete(msg.id);
    return;
  }
  if (msg.method === "Runtime.consoleAPICalled") {
    const text = (msg.params.args || [])
      .map((a) => a.value ?? a.description ?? a.type)
      .join(" ");
    console.log(`[console.${msg.params.type}] ${text}`);
  }
  if (msg.method === "Runtime.exceptionThrown") {
    const d = msg.params.exceptionDetails;
    console.log(`[exception] ${d.text} ${d.exception?.description || ""}`);
  }
  if (msg.method === "Log.entryAdded") {
    console.log(`[log.${msg.params.entry.level}] ${msg.params.entry.text}`);
  }
});

await new Promise((r) => ws.addEventListener("open", r));
await send("Runtime.enable");
await send("Network.enable");
await send("Network.setCacheDisabled", { cacheDisabled: true });
await send("Log.enable");
await send("Page.enable");
await send("Page.navigate", { url });
await new Promise((r) => setTimeout(r, waitMs));

const where = await send("Runtime.evaluate", {
  expression: "location.href", returnByValue: true });
console.log("url:", where.result?.value);
const out = await send("Runtime.evaluate", {
  expression: "document.getElementById('log')?.innerText || '(no log element)'",
  returnByValue: true,
});
console.log("---- page status ----");
console.log(out.result?.value);
ws.close();
process.exit(0);
