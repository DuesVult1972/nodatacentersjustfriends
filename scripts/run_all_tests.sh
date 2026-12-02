#!/bin/bash
# Every test (11-28, Butch: "do any other tests as well, we are backlogged"): one at a time, one
# summary line each. Needs the test file server: node scripts/testserver.mjs (port 8795).
cd "$(dirname "$0")/.."
O=http://127.0.0.1:8795; R=tests/fixtures/reference_0.6b.json
curl -s -m 3 $O/status >/dev/null || { echo "start the test server: node scripts/testserver.mjs"; exit 1; }
.venv/bin/python3 scripts/export_page.py >/dev/null
run() { local name=$1; shift; local t0=$(date +%s); local out; out=$("$@" 2>&1); local code=$?
  local last=$(echo "$out" | grep -E "ALL PASS|FAILED|FAIL" | tail -1)
  [ -z "$last" ] && last=$(echo "$out" | tail -1)
  printf "%-22s %4ss  %s\n" "$name" $(( $(date +%s) - t0 )) "${last:0:150}"
  [ $code -ne 0 ] || echo "$last" | grep -q "FAIL" && echo "$out" | grep -E "^FAIL|DIFF|Error" | head -5 | sed 's/^/      /'
  rm -rf /tmp/ndcjf-meet-* 2>/dev/null; }
for t in directory credit fairqueue reserve borrow storage_cap scout_route sticky climb pageapp stall prompt kit continue edit_ui app_ui chat_relink; do run $t node scripts/${t}_test.mjs $O $R; done
run rows              node scripts/rows_test.mjs
for t in hub_edges hub; do run $t node scripts/${t}_test.mjs $O $R; done
for t in pagefleet parity mathcheck contribute outage private crews meet_reconnect; do run $t node scripts/${t}_test.mjs $O $R; done
run words_local       node scripts/words_local_test.mjs $O $R
run words_local_direct env DIRECT=1 node scripts/words_local_test.mjs $O $R
run words_local_phone env PHONE=1 DIRECT=1 node scripts/words_local_test.mjs $O $R
run relay             env RELAY=1 node scripts/contribute_test.mjs $O $R
run memtest_browser   node scripts/memtest_browser_test.mjs
run joined_browser    node scripts/joined_browser_test.mjs
run q4gl_browser      node scripts/q4gl_browser_test.mjs
run page_browser      node scripts/page_browser_test.mjs $O $R
run meet_unit         bash -c 'cd meet && npm test'
run python            .venv/bin/python3 -m unittest discover -s tests -t .
