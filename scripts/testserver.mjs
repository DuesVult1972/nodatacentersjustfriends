// The test file server (11-27): serves the small test model's files for the page-host tests,
// the way the live site does (model description, tokenizer, edges, one layer at a time with its
// manifest) plus the device code. It replaced the retired Python host as the tests' origin.
//
//   node scripts/testserver.mjs [port=8795] [fixtures=fixtures/qwen3-0.6b]
//
// Fixtures are cut once (scripts/make_fixtures.py) and checked byte for byte by the tests.
import http from 'node:http';
import { readFileSync, existsSync, statSync, createReadStream } from 'node:fs';
import { join } from 'node:path';

const ROOT = new URL('..', import.meta.url).pathname;
const PORT = +(process.argv[2] || 8795);
const DIR = join(ROOT, process.argv[3] || 'fixtures/qwen3-0.6b');
if (!existsSync(join(DIR, 'model'))) { console.error(`no fixtures in ${DIR}: run scripts/make_fixtures.py`); process.exit(1); }
const model = JSON.parse(readFileSync(join(DIR, 'model'), 'utf8'));
const shaderPath = join(ROOT, 'meet/public/shader.js');

const send = (res, code, body, type = 'application/json') => {
  res.writeHead(code, { 'Content-Type': type, 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-store' });
  res.end(typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body));
};
const file = (res, path, type = 'application/octet-stream') => {
  if (!existsSync(path)) return send(res, 404, { error: 'not found' });
  res.writeHead(200, { 'Content-Type': type, 'Content-Length': statSync(path).size, 'Access-Control-Allow-Origin': '*' });
  createReadStream(path).pipe(res);
};

http.createServer((req, res) => {
  const url = new URL(req.url, 'http://x');
  const p = url.pathname;
  if (p === '/status' || p === '/healthz') return send(res, 200, { status: 'ready', model: model.model_id, test: true });
  if (p === '/shader.js') {
    if (!existsSync(shaderPath)) return send(res, 404, { error: 'run scripts/export_page.py first' });
    return file(res, shaderPath, 'text/javascript');
  }
  if (p === '/host/model') return file(res, join(DIR, 'model'), 'application/json');
  if (p === '/host/tokenizer.json' || p === '/scout/tokenizer.json') return file(res, join(DIR, 'tokenizer.json'), 'application/json');
  if (p === '/host/edges/meta') return file(res, join(DIR, 'edges_meta'), 'application/json');
  if (p === '/host/edges') return file(res, join(DIR, 'edges.bin'));
  if (p === '/scout/local/info') return send(res, 200, { available: false, why: 'no Scout in the test server' });
  if (p === '/shard') {
    const a = +url.searchParams.get('start'), b = +url.searchParams.get('end');
    const m = url.searchParams.get('model');
    if (m && m !== model.shard_model) return send(res, 404, { error: 'no such model here' });
    if (!(b === a + 1)) return send(res, 400, { error: 'one layer at a time (devices load layer by layer)' });
    if (url.searchParams.get('meta')) return file(res, join(DIR, 'shard', `${a}.json`), 'application/json');
    return file(res, join(DIR, 'shard', `${a}.bin`));
  }
  return send(res, 404, { error: 'not found' });
}).listen(PORT, '127.0.0.1', () => console.log(`test server: ${model.model_id} on http://127.0.0.1:${PORT}`));
