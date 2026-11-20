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
        for path, needle in (("/", "What do we want to compute today?"),
                             ("/worker", "Join the compute pool"),
                             ("/classic", "<html"), ("/worker/classic", "Contribute this device")):
            status, body = self.get(path)
            self.assertEqual(status, 200, path)
            self.assertIn(needle, body, path)

    def test_status_counts_are_distinct(self):
        _, body = self.get("/friends/status")
        st = json.loads(body)
        self.assertTrue(st["demo"])
        self.assertEqual(st["counts"]["online"], 4)        # 3 serving + 1 standby
        self.assertEqual(st["counts"]["contributing"], 3)
        self.assertEqual(st["counts"]["active"], 0)        # no Heavy answer running
        self.assertTrue(st["heavy"]["preview"])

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
        self.assertEqual(st["counts"]["active"], 3)
        self.post(f"/jobs/{job['id']}/cancel", {})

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
