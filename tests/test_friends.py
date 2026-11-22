"""Job board + friends pages (2026-11-20). No model is loaded."""
import json
import sys
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mesh.jobs import JobBoard  # noqa: E402


def wait(board, jid, statuses, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        j = board.get(jid)
        if j["status"] in statuses:
            return j
        time.sleep(0.02)
    raise AssertionError(f"job {jid} stuck at {board.get(jid)['status']}")


class JobBoardTest(unittest.TestCase):
    def make(self, slots=1, gate=None, fail=False, ok=True):
        def run(messages, n, emit):
            if gate is not None:
                gate.wait(5)
            if fail:
                raise RuntimeError("boom")
            for w in ("a ", "b ", "c "):
                emit(w)
                time.sleep(0.01)
        return JobBoard(runners={"heavy": run}, slots={"heavy": threading.BoundedSemaphore(slots)},
                        available={"heavy": lambda: (ok, "" if ok else "pool not ready", "M")})

    def test_ready_with_text_and_model(self):
        b = self.make()
        j = b.submit("heavy", [{"role": "user", "content": "hi"}])
        out = wait(b, j.id, ("ready",))
        self.assertEqual(out["text"], "a b c ")
        self.assertEqual(out["model"], "M")
        self.assertIsNotNone(out["completed_at"])

    def test_queue_position_then_runs(self):
        gate = threading.Event()
        b = self.make(slots=1, gate=gate)
        first = b.submit("heavy", [{"role": "user", "content": "1"}])
        wait(b, first.id, ("processing",))
        second = b.submit("heavy", [{"role": "user", "content": "2"}])
        third = b.submit("heavy", [{"role": "user", "content": "3"}])
        self.assertEqual(b.get(second.id)["queue_position"], 1)
        self.assertEqual(b.get(third.id)["queue_position"], 2)
        self.assertEqual(b.counts()["heavy"], {"queued": 2, "processing": 1})
        gate.set()
        for j in (first, second, third):
            wait(b, j.id, ("ready",))

    def test_cancel_while_queued_and_processing(self):
        gate = threading.Event()
        b = self.make(slots=1, gate=gate)
        running = b.submit("heavy", [{"role": "user", "content": "1"}])
        wait(b, running.id, ("processing",))
        queued = b.submit("heavy", [{"role": "user", "content": "2"}])
        self.assertTrue(b.cancel(queued.id))
        wait(b, queued.id, ("cancelled",))
        self.assertTrue(b.cancel(running.id))
        gate.set()
        wait(b, running.id, ("cancelled",))
        self.assertFalse(b.cancel(running.id))          # already finished

    def test_failure_is_reported(self):
        b = self.make(fail=True)
        j = b.submit("heavy", [{"role": "user", "content": "x"}])
        out = wait(b, j.id, ("failed",))
        self.assertIn("boom", out["error"])

    def test_unavailable_mode_refuses(self):
        b = self.make(ok=False)
        with self.assertRaises(RuntimeError):
            b.submit("heavy", [{"role": "user", "content": "x"}])

    def test_last_message_must_be_user(self):
        b = self.make()
        with self.assertRaises(ValueError):
            b.submit("heavy", [{"role": "assistant", "content": "x"}])


class PagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import friends_demo
        from mesh.host import make_handler

        cls.state = friends_demo.make_state()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.state))
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.status, r.read().decode()

    def post(self, path, obj):
        req = urllib.request.Request(self.base + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_pages_serve(self):
        for path, needle in (("/", "Let me gather some information"),
                             ("/worker", "Let me gather some information"),   # same app
                             ("/classic", "<html"), ("/worker/classic", "Contribute this device")):
            status, body = self.get(path)
            self.assertEqual(status, 200, path)
            self.assertIn(needle, body, path)

    def test_device_identify_and_confirm(self):
        import os
        import tempfile
        os.environ["NODATACENTERSJUSTFRIENDS_SIGNATURES"] = os.path.join(tempfile.mkdtemp(), "s.jsonl")
        import importlib

        import mesh.devices
        importlib.reload(mesh.devices)
        status, body = self.get("/probe")
        self.assertEqual(status, 200)
        self.assertIn("Which device is this really?", body)
        sig = {"ua": "Mozilla/5.0 (Macintosh)", "touch": 5, "w": 820, "h": 1180, "dpr": 2}
        _, ident = self.post("/device/identify", sig)
        self.assertEqual(ident["confidence"], "narrowed")
        code, out = self.post("/probe/report", {"sig": sig, "model": "iPad Air 11-inch (M2)"})
        self.assertEqual(code, 400)                          # no invite code: not saved
        code, out = self.post("/probe/report", {"sig": sig, "model": "iPad Air 11-inch (M2)", "token": "demo"})
        self.assertEqual((code, out["now"]["confidence"]), (200, "confirmed"))

    def test_plan_quick_vs_crew_sized(self):
        _, out = self.post("/scout/plan", {"text": "hi there"})
        self.assertEqual(out["do"], "scout")
        _, out = self.post("/scout/plan", {"text": "Plan a weekend trip for my family"})
        self.assertEqual(out["do"], "build")             # host is eligible + crew up

    def test_clarify_asks_then_finishes(self):
        goal = "Plan a weekend trip for my family"
        _, q1 = self.post("/scout/clarify", {"goal": goal, "qa": []})
        self.assertFalse(q1["done"])
        self.assertEqual((q1["kind"], q1["n"], q1["of"]), ("plan", 1, 3))
        self.assertTrue(q1["question"].endswith("?") and q1["choices"])
        qa = [{"label": "Who", "q": q1["question"], "a": "Family of four"}]
        _, q2 = self.post("/scout/clarify", {"goal": goal, "qa": qa})
        self.assertEqual(q2["n"], 2)
        qa += [{"label": "When", "q": q2["question"], "a": "skip"},
               {"label": "Limits", "q": "budget?", "a": "Under $500"}]
        _, done = self.post("/scout/clarify", {"goal": goal, "qa": qa, "note": "We live in SC"})
        self.assertTrue(done["done"])
        self.assertIn("- Who: Family of four", done["brief"])
        self.assertNotIn("When", done["brief"])             # skipped answers stay out
        self.assertIn("About this project: We live in SC", done["brief"])
        _, early = self.post("/scout/clarify", {"goal": goal, "qa": qa[:1], "stop": True})
        self.assertTrue(early["done"])                      # "that's enough, build it"

    def test_status_counts_are_distinct(self):
        _, body = self.get("/friends/status")
        st = json.loads(body)
        self.assertTrue(st["demo"])
        self.assertEqual(st["counts"]["online"], 5)        # 4 serving (one in Scout's pool) + 1 standby
        self.assertEqual(st["counts"]["contributing"], 4)
        self.assertEqual(st["counts"]["active"], 0)        # no crew answer running
        self.assertTrue(st["crew"]["preview"])
        osaka = [r for r in st["regions"] if r["name"] == "Osaka"][0]
        self.assertEqual(osaka["online"], "fewer than 3")  # privacy threshold
        self.assertNotIn("dev", json.dumps(st["gear"]))     # device ids never leave the host
        self.assertTrue(st["me"]["eligible"])               # tests call from 127.0.0.1 = host

    def test_light_job_end_to_end(self):
        status, job = self.post("/jobs", {"mode": "light",
                                          "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        for _ in range(200):
            _, body = self.get("/jobs/" + job["id"])
            j = json.loads(body)
            if j["status"] == "ready":
                break
            time.sleep(0.05)
        self.assertEqual(j["status"], "ready")
        self.assertIn("demo answer", j["text"])

    def test_heavy_active_count_while_running(self):
        status, job = self.post("/jobs", {"mode": "heavy",
                                          "messages": [{"role": "user", "content": "deep"}]})
        self.assertEqual(status, 200)
        for _ in range(100):
            st = json.loads(self.get("/friends/status")[1])
            if st["counts"]["active"]:
                break
            time.sleep(0.05)
        self.assertEqual(st["counts"]["active"], 4)
        self.post(f"/jobs/{job['id']}/cancel", {})

    def test_auto_routes_quick_to_scout_and_deep_to_crew(self):
        _, quick = self.post("/jobs", {"messages": [{"role": "user", "content": "hi there"}]})
        self.assertEqual(quick["mode"], "light")
        self.assertIn("Scout answered", quick["note"])
        _, deep = self.post("/jobs", {"messages": [{"role": "user", "content": "Plan a 3-day launch"}]})
        self.assertEqual(deep["mode"], "heavy")
        self.assertIn("called the crew", deep["note"])
        self.post(f"/jobs/{deep['id']}/cancel", {})

    def test_eligibility_rules(self):
        from mesh.friends import eligibility
        self.assertTrue(eligibility(self.state, "", "127.0.0.1")[0])
        self.assertFalse(eligibility(self.state, "", "10.0.0.9")[0])               # not in the crew
        self.assertTrue(eligibility(self.state, "demo-dev-1", "10.0.0.9")[0])      # helping, has work
        ok, why = eligibility(self.state, "demo-dev-4", "10.0.0.9")                # joined, standing by, no layers
        self.assertFalse(ok)
        self.assertIn("finishing setup", why)
        # 11-21: carrying layers counts as contributing, even before any verified work
        peer = self.state.fleet.peers[0]
        old_work, peer.forwards_ok = peer.forwards_ok, 0
        try:
            ok, why = eligibility(self.state, "demo-dev-1", "10.0.0.9")            # serving layers 0-3, no work yet
            self.assertTrue(ok)
            self.assertIn("carrying layers 0–3", why)
        finally:
            peer.forwards_ok = old_work
        # 11-21: checked + measured, but the planner gave it no layers (a fast Mac beat
        # a phone over the internet): it volunteered, so the crew is open to it
        from unittest import mock
        from mesh import friends
        standby = [{"name": "iPhone", "dev": "ian-phone", "state": "standby", "layers": None,
                    "ms_per_layer": 5.97, "work": 0}]
        with mock.patch.object(friends, "_peers", return_value=standby):
            ok, why = eligibility(self.state, "ian-phone", "203.0.113.7")
        self.assertTrue(ok)
        self.assertIn("standby", why)

    def test_recent_contributor_keeps_access_while_away(self):
        from unittest import mock
        from mesh import friends
        standby = [{"name": "iPhone", "dev": "phone-1", "state": "standby", "layers": None, "ms_per_layer": 6.7, "work": 0}]
        with mock.patch.object(friends, "_peers", return_value=standby):
            self.assertTrue(friends.eligibility(self.state, "phone-1", "203.0.113.7")[0])
        with mock.patch.object(friends, "_peers", return_value=[]):            # screen locked: dropped
            ok, why = friends.eligibility(self.state, "phone-1", "203.0.113.7")
            self.assertTrue(ok)
            self.assertIn("last 30 minutes", why)
            self.assertFalse(friends.eligibility(self.state, "never-joined", "203.0.113.8")[0])
            self.state.recent_contrib["phone-1"] -= 31 * 60                    # long gone
            self.assertFalse(friends.eligibility(self.state, "phone-1", "203.0.113.7")[0])

    def test_fox_assets(self):
        with urllib.request.urlopen(self.base + "/static/fox/hero.webp") as r:
            self.assertEqual(r.headers["Content-Type"], "image/webp")
            self.assertGreater(len(r.read()), 1000)
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/static/fox/../friends.py")

    def test_bad_requests(self):
        self.assertEqual(self.post("/jobs", {"mode": "nope", "messages": [
            {"role": "user", "content": "x"}]})[0], 400)
        try:
            self.get("/jobs/missing")
            self.fail("expected 404")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 404)


if __name__ == "__main__":
    unittest.main()


class ScoutPoolRunnerTest(unittest.TestCase):
    """Scout answers through its pool of devices when it is up, and the host Mac's
    Scout takes over when a pool device has dropped (before any word is out)."""

    def run_light(self, state):
        j = state.jobs.submit("light", [{"role": "user", "content": "hi"}], max_tokens=6)
        return wait(state.jobs, j.id, ("ready", "failed"))

    def test_pool_then_fallback(self):
        import friends_demo as fd
        state = fd.make_state()
        self.assertEqual(state.jobs.available["light"]()[2], "Qwen3-1.7B (DEMO)")      # no pool: the Mac
        state.scout_pool = fd.FakeModel(0.0, "scout")
        state.scout_pool.pipeline = fd.FakePipeline()
        self.assertIn("pool of devices", state.jobs.available["light"]()[2])
        self.assertTrue(self.run_light(state)["text"].startswith("Scout's pool"))
        state.scout_pool.pipeline = fd.DroppedPipeline()
        out = self.run_light(state)
        self.assertEqual(out["status"], "ready")
        self.assertTrue(out["text"].startswith("Here is a demo answer"))                 # the Mac answered

    def test_pool_drops_mid_answer_mac_starts_over(self):
        import friends_demo as fd
        state = fd.make_state()

        class DiesMidAnswer(fd.FakeModel):
            def generate_ids(self, ids, max_tokens=8, temperature=0.0, on_token=None, **kw):
                on_token(1, "Half an ")
                on_token(2, "answer")
                raise ConnectionError("iPhone did not answer request 9 within 30s")
        state.scout_pool = DiesMidAnswer(0.0, "scout")
        state.scout_pool.pipeline = fd.FakePipeline()
        out = self.run_light(state)
        self.assertEqual(out["status"], "ready")
        self.assertTrue(out["text"].startswith("Here is a demo answer"), out["text"])   # no leftover half answer
        self.assertNotIn("Half an", out["text"])


class ProjectMemoryTest(unittest.TestCase):
    """11-21: a project's notes + memory reach the model as one leading note."""

    def test_leading_project_note_is_kept(self):
        from mesh.friends import messages_ids

        class Tok:
            def apply_chat_template(self, msgs, **kw):
                self.seen = msgs
                return "x"

            def encode(self, text, **kw):
                return [1]
        t = Tok()
        messages_ids(t, [{"role": "system", "content": "About this project (Meals): vegan, $80/week"},
                         {"role": "user", "content": "dinner ideas?"}])
        self.assertEqual(t.seen[0]["role"], "system")
        self.assertIn("vegan", t.seen[0]["content"])
        messages_ids(t, [{"role": "user", "content": "hi"}, {"role": "system", "content": "sneaky"}])
        self.assertEqual([m["role"] for m in t.seen], ["user"])         # only a LEADING note counts

    def test_brief_carries_project_memory(self):
        from mesh.friends import build_brief
        b = build_brief("Plan dinners", [], "About this project (Meals): vegan\nWhat we have worked out in this project so far:\n- no nuts")
        self.assertIn("no nuts", b)
        self.assertEqual(b.count("About this project"), 1)


class FitContextTest(unittest.TestCase):
    """11-21: a long follow-up overran a device's conversation room ("!!!!")."""

    class Tok:      # one token per word, so the numbers are easy to read
        def apply_chat_template(self, msgs, **kw):
            return " ".join(m["role"] + " " + m["content"] for m in msgs)

        def encode(self, text, **kw):
            return text.split()

    def test_long_chat_is_trimmed_to_fit(self):
        from mesh.friends import fit_context
        msgs = [{"role": "system", "content": "project " * 50},
                {"role": "user", "content": "plan " * 400},
                {"role": "assistant", "content": "mealplan " * 900},
                {"role": "user", "content": "vegan please"}]
        ids, mt = fit_context(self.Tok(), msgs, 600, ctx=1024)
        self.assertLessEqual(len(ids) + mt, 1024)
        self.assertEqual(ids[-2:], ["vegan", "please"])            # the newest message always survives
        self.assertIn("project", ids)                              # and the project note
        self.assertGreaterEqual(mt, 128)

    def test_short_chat_untouched(self):
        from mesh.friends import fit_context
        ids, mt = fit_context(self.Tok(), [{"role": "user", "content": "hi there"}], 600, ctx=2048)
        self.assertEqual(ids, ["user", "hi", "there"])
        self.assertEqual(mt, 600)


class BuilderTest(unittest.TestCase):
    def test_kinds_and_parse(self):
        from mesh.friends import kind_of, parse_question
        self.assertEqual(kind_of("write an email to my landlord"), "write")
        self.assertEqual(kind_of("debug this python script"), "code")
        self.assertEqual(kind_of("compare two phones"), "compare")
        self.assertEqual(kind_of("tell me about whales in depth"), "other")
        self.assertEqual(parse_question("QUESTION: How many people are going?\nCHOICES: 2 | 4 | 6"),
                         ("How many people are going?", ["2", "4", "6"]))
        self.assertIsNone(parse_question("Sure! Here is a plan for your trip."))
        self.assertIsNone(parse_question("QUESTION: no question mark here"))


class RouteTest(unittest.TestCase):
    def test_route_rules(self):
        from mesh.friends import route
        self.assertEqual(route("what's 2+2")[0], "scout")
        self.assertEqual(route("Can you plan my week?")[0], "crew")
        self.assertEqual(route("word " * 70)[0], "crew")
        self.assertEqual(route("ask the crew: what's 2+2")[0], "crew")
        self.assertEqual(route("just you, Scout: plan my week")[0], "scout")
        self.assertEqual(route("explain the planet Mars")[0], "scout")     # 'plan' needs a whole word
