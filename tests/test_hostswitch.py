"""Host switch (Decision #184): records move, handoff drains, the standby takes over only
when the host is gone AND the tunnel has no live connector."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from mesh import hostswitch as hs


class RecordsTest(unittest.TestCase):
    def test_bundle_restore_roundtrip(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            env_a = {"NODATACENTERSJUSTFRIENDS_LIMITS": f"{a}/l.json",
                     "NODATACENTERSJUSTFRIENDS_SIGNATURES": f"{a}/s.jsonl",
                     "NODATACENTERSJUSTFRIENDS_RUN_DIR": f"{a}/run"}
            env_b = {"NODATACENTERSJUSTFRIENDS_LIMITS": f"{b}/l.json",
                     "NODATACENTERSJUSTFRIENDS_SIGNATURES": f"{b}/s.jsonl",
                     "NODATACENTERSJUSTFRIENDS_RUN_DIR": f"{b}/run"}
            Path(a, "run").mkdir()
            Path(a, "l.json").write_text('{"dev1": {"best": 7}}')
            Path(a, "run", "invite_token").write_text("maple-otter")
            with mock.patch.dict(os.environ, env_a):
                files = hs.bundle()
            self.assertEqual(set(files), {"device_limits.json", "invite_token"})   # no signatures yet
            with mock.patch.dict(os.environ, env_b):
                self.assertEqual(sorted(hs.restore(files)), ["device_limits.json", "invite_token"])
            self.assertEqual(Path(b, "l.json").read_text(), '{"dev1": {"best": 7}}')
            self.assertEqual(Path(b, "run", "invite_token").read_text(), "maple-otter")
            self.assertEqual(oct(Path(b, "run", "invite_token").stat().st_mode & 0o777), "0o600")

    def test_host_key_made_once_private(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"NODATACENTERSJUSTFRIENDS_RUN_DIR": d}):
            os.environ.pop("NODATACENTERSJUSTFRIENDS_HOST_KEY", None)
            k = hs.host_key()
            self.assertEqual(k, hs.host_key())
            self.assertEqual(oct(Path(d, "host_key").stat().st_mode & 0o777), "0o600")


class MoverTest(unittest.TestCase):
    def test_drains_then_hands_off(self):
        busy = [2]
        m = hs.Mover(lambda: busy[0])
        with mock.patch.object(hs, "DRAIN_S", 5):
            self.assertTrue(m.start())
            self.assertFalse(m.start())               # once
            time.sleep(0.7)
            self.assertTrue(m.moving)
            self.assertFalse(m.handed_off)            # jobs still running
            busy[0] = 0
            time.sleep(0.8)
            self.assertTrue(m.handed_off)

    def test_gives_up_waiting_after_drain_s(self):
        m = hs.Mover(lambda: 1)
        with mock.patch.object(hs, "DRAIN_S", 0.3):
            m.start()
            time.sleep(1.0)
        self.assertTrue(m.handed_off)


class StandbyTest(unittest.TestCase):
    def make(self, live):
        took = []
        sb = hs.Standby("http://x", "t", "k", lambda: live[0], lambda: took.append(1),
                        poll_s=0.01, silent_s=30, log=lambda m: None)
        return sb, took

    def test_never_saw_host_never_takes_over(self):
        sb, _ = self.make([False])
        self.assertEqual(sb.should_take_over(time.time()), "")

    def test_silent_host_and_no_connector(self):
        sb, _ = self.make([False])
        sb.last_ok = time.time() - 31
        self.assertIn("silent", sb.should_take_over(time.time()))

    def test_frozen_host_keeps_connector_no_takeover(self):
        sb, _ = self.make([True])
        sb.last_ok = time.time() - 600
        self.assertEqual(sb.should_take_over(time.time()), "")

    def test_unknown_connector_never_takes_over(self):
        sb, _ = self.make([None])
        sb.last_ok = time.time() - 600
        self.assertEqual(sb.should_take_over(time.time()), "")

    def test_handoff_waits_for_connector_to_go(self):
        live = [True]
        sb, _ = self.make(live)
        sb.last_ok, sb.handed_off = time.time(), True
        self.assertEqual(sb.should_take_over(time.time()), "")
        live[0] = False
        self.assertEqual(sb.should_take_over(time.time()), "handed off")

    def test_recent_host_not_silent(self):
        sb, _ = self.make([False])
        sb.last_ok = time.time() - 5
        self.assertEqual(sb.should_take_over(time.time()), "")

    def test_cloudflare_parse(self):
        def run(out, rc=0):
            return mock.Mock(stdout=out, stderr="", returncode=rc)
        with mock.patch.object(hs.subprocess, "run", return_value=run("Your tunnel abc does not have any active connection.")):
            self.assertIs(hs.cloudflare_connected("t"), False)
        with mock.patch.object(hs.subprocess, "run", return_value=run("NAME: t\nCONNECTOR ID  CREATED\nabc 2026")):
            self.assertIs(hs.cloudflare_connected("t"), True)
        with mock.patch.object(hs.subprocess, "run", return_value=run("error: no cert", 1)):
            self.assertIsNone(hs.cloudflare_connected("t"))


if __name__ == "__main__":
    unittest.main()
