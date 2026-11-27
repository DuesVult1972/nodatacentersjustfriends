// Scout or the crew (11-27, the Python host's rule ported to the page).
//   node scripts/scout_route_test.mjs
const ROOT = new URL('..', import.meta.url).pathname;
const { scoutRoute } = await import(ROOT + 'mesh/static/contribute.mjs');
const cases = [['what is the capital of France?', 'scout'], ['plan a trip to Florida for 5 days', 'crew'],
  ['ask the crew: why is the sky blue', 'crew'], ['just you: write an essay on rome', 'scout'], ['compare iphone and android', 'crew'],
  ['how do I bake bread', 'scout'], ['explain ' + 'x '.repeat(70), 'crew'], ['write code for a todo app', 'crew'], ['planet facts', 'scout']];
let bad = 0;
for (const [t, w] of cases) { const [r, why] = scoutRoute(t); if (r !== w) { bad++; console.log('WRONG', t.slice(0, 40), r, why); } }
console.log(bad ? `${bad} FAILED` : 'SCOUT ROUTE: ALL PASS');
process.exit(bad ? 1 : 0);
