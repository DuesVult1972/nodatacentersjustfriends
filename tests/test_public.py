"""The gate for going online (mesh/public.py): what the internet can and cannot do."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mesh import public  # noqa: E402

REMOTE = {"CF-Connecting-IP": "203.0.113.7", "CF-Ray": "abc"}     # what a tunnel adds


class PublicGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import friends_demo as fd
        from mesh.host import make_handler
        public.PUBLIC = True
        cls.state = fd.make_state()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.state))
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        public.PUBLIC = False

    def setUp(self):
        public._hits.clear(); public._blocked.clear(); public._jobs.clear()

    def req(self, path, headers=None, data=None):
        r = urllib.request.Request(self.base + path, data=json.dumps(data).encode() if data is not None else None,
                                   headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(r) as resp:
                return resp.status, dict(resp.headers), resp.read().decode(errors='replace')
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read().decode(errors='replace')

    def test_internet_needs_the_invite(self):
        code, _, body = self.req("/", REMOTE)
        self.assertEqual(code, 401)
        self.assertIn("Got an invite code?", body)
        self.assertNotIn("didn’t work", body)
        code, _, _ = self.req("/friends/status", REMOTE)
        self.assertEqual(code, 401)
        self.assertEqual(self.req("/static/fox/surprised.webp", REMOTE)[0], 200)   # the fox on that page

    def test_www_goes_to_the_one_address(self):
        import http.client
        c = http.client.HTTPConnection(self.base.split("//")[1])
        c.request("GET", "/?token=demo", headers={**REMOTE, "Host": "www.nodatacentersjustfriends.com"})
        r = c.getresponse()
        self.assertEqual(r.status, 308)
        self.assertEqual(r.getheader("Location"), "https://nodatacentersjustfriends.com/?token=demo")
        c.close()
        c = http.client.HTTPConnection(self.base.split("//")[1])
        c.request("GET", "/", headers={**REMOTE, "Host": "www.evil.com/x"})   # junk host: no open redirect
        self.assertNotEqual(c.getresponse().status, 308)
        c.close()

    def test_typed_code_any_case_and_spacing(self):
        old = self.state.token
        self.state.token = "maple-otter-river-cloud-07"
        try:
            for typed in ("maple-otter-river-cloud-07", "Maple Otter River Cloud 7", " maple.otter.river.cloud.07 "):
                from urllib.parse import quote
                code, headers, _ = self.req("/?token=" + quote(typed), REMOTE)
                self.assertEqual(code, 200, typed)
                self.assertIn("ndc_token=maple-otter-river-cloud-07", headers.get("Set-Cookie", ""))
            code, _, body = self.req("/?token=maple-otter-river-cloud-08", REMOTE)
            self.assertEqual(code, 401)
            self.assertIn("didn’t work", body)
        finally:
            self.state.token = old

    def test_crowd_guessing_is_capped(self):
        old = public.LIMITS["badtoken_all"]
        public.LIMITS["badtoken_all"] = (5, 600)
        try:
            codes = [self.req("/?token=wrong", {"CF-Connecting-IP": f"198.51.100.{i}", "CF-Ray": "x"})[0] for i in range(8)]
            self.assertEqual(codes[:5], [401] * 5)
            self.assertEqual(codes[5:], [429] * 3)     # each address tried once, the crowd hit the cap
            self.assertEqual(self.req("/?token=demo", {"CF-Connecting-IP": "198.51.100.99", "CF-Ray": "x"})[0], 200)
        finally:
            public.LIMITS["badtoken_all"] = old

    def test_lost_pages_can_find_the_host_again(self):
        code, _, body = self.req("/friends/status", {**REMOTE, "Cookie": "ndc_token=demo"})
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body).get("code"))            # the page polls this after losing the host
        self.assertEqual(self.req("/status", {**REMOTE, "Cookie": "ndc_token=demo"})[0], 404)   # device list stays private

    def test_invite_link_sets_a_locked_cookie(self):
        code, headers, _ = self.req("/?token=demo", REMOTE)
        self.assertEqual(code, 200)
        cookie = headers.get("Set-Cookie", "")
        for flag in ("ndc_token=demo", "HttpOnly", "Secure", "SameSite=Strict"):
            self.assertIn(flag, cookie)
        self.assertEqual(headers.get("Referrer-Policy"), "no-referrer")
        code, _, body = self.req("/friends/status", {**REMOTE, "Cookie": "ndc_token=demo"})
        self.assertEqual(code, 200)

    def test_the_internet_is_never_the_host(self):
        _, _, body = self.req("/friends/status", {**REMOTE, "Cookie": "ndc_token=demo"})
        me = json.loads(body)["me"]
        self.assertFalse(me["eligible"])
        self.assertFalse(me.get("host"))
        spoof = {"X-Forwarded-For": "127.0.0.1", "Cookie": "ndc_token=demo"}           # forged "I'm local"
        me = json.loads(self.req("/friends/status", spoof)[2])["me"]
        self.assertFalse(me["eligible"])
        self.assertTrue(json.loads(self.req("/friends/status")[2])["me"]["eligible"])   # this Mac still is

    def test_developer_pages_are_closed_to_the_internet(self):
        auth = {**REMOTE, "Cookie": "ndc_token=demo"}
        for path in ("/classic", "/worker/classic", "/fleet", "/diag/echo"):
            self.assertEqual(self.req(path, auth)[0], 404, path)
        self.assertEqual(self.req("/chat", auth, {"prompt": "hi"})[0], 404)
        self.assertEqual(self.req("/classic")[0], 200)                                  # still fine locally

    def test_wrong_codes_lock_out(self):
        for _ in range(11):
            code = self.req("/friends/status", {**REMOTE, "X-NDC-Token": "guess"})[0]
        self.assertEqual(code, 429)
        self.assertEqual(self.req("/friends/status", {**REMOTE, "Cookie": "ndc_token=demo"})[0], 429)  # for a while

    def test_three_questions_in_line_per_address(self):
        auth = {**REMOTE, "Cookie": "ndc_token=demo"}
        msg = {"mode": "light", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200}
        codes = [self.req("/jobs", auth, msg)[0] for _ in range(4)]
        self.assertEqual(codes[:3], [200, 200, 200])
        self.assertEqual(codes[3], 429)


class UploadCapTest(unittest.TestCase):
    def test_pacing(self):
        import time
        cap = public.UploadCap(8.0)          # 8 Mbps = 1 MB/s
        t = time.time()
        for _ in range(4):
            cap.wait(250_000)
        self.assertGreater(time.time() - t, 0.7)


if __name__ == "__main__":
    unittest.main()
