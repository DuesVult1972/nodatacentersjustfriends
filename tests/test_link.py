"""Shareable links: URL building, .webloc output, LAN address discovery."""
from __future__ import annotations

import contextlib
import io
import json
import os
import plistlib
import tempfile
import unittest
from pathlib import Path

from mesh.link import build_link, lan_addresses, main as link_main, port_open, write_webloc


class LinkTests(unittest.TestCase):
    def test_build_link_normalises_path(self):
        self.assertEqual(build_link("192.168.0.2", 8765, "gpu/selftest"),
                         "http://192.168.0.2:8765/gpu/selftest")
        self.assertEqual(build_link("10.0.0.5", 9000),
                         "http://10.0.0.5:9000/gpu/selftest?start=0&end=28")

    def test_webloc_is_a_plist_safari_understands(self):
        path = Path("/tmp/test-qwen-link.webloc")
        write_webloc(path, "http://192.168.0.2:8765/gpu/selftest")
        data = plistlib.loads(path.read_bytes())
        self.assertEqual(data, {"URL": "http://192.168.0.2:8765/gpu/selftest"})

    def test_lan_addresses_excludes_loopback(self):
        for address in lan_addresses():
            self.assertFalse(address.startswith("127."), address)

    def test_closed_port_is_reported(self):
        self.assertFalse(port_open("127.0.0.1", 9, timeout=0.3))

    def test_worker_link_without_host_json_explains_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = os.getcwd()
            os.chdir(tmp)
            try:
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    code = link_main(["--worker"])
            finally:
                os.chdir(here)
        self.assertEqual(code, 1)
        self.assertIn("mesh.cli host", err.getvalue())

    def test_worker_link_reads_host_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = os.getcwd()
            os.chdir(tmp)
            try:
                Path("host.json").write_text(json.dumps({
                    "url": "https://192.168.0.9:8770/worker?token=abc&name=device",
                    "token": "abc", "port": 8770, "layers": [0, 4]}))
                out = Path("worker.webloc")
                with contextlib.redirect_stdout(io.StringIO()):
                    code = link_main(["--worker", "--out", str(out), "--json"])
                data = plistlib.loads(out.read_bytes())
            finally:
                os.chdir(here)
        self.assertIn(code, (0, 2))
        self.assertIn("/worker?token=abc", data["URL"])


if __name__ == "__main__":
    unittest.main()
