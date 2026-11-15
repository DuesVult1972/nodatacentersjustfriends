"""Shareable links: URL building, .webloc output, LAN address discovery."""
from __future__ import annotations

import plistlib
import unittest
from pathlib import Path

from mesh.link import build_link, lan_addresses, port_open, write_webloc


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


if __name__ == "__main__":
    unittest.main()
