"""Self-signed cert generation and the secure-context requirement."""
from __future__ import annotations

import ssl
import subprocess
import tempfile
import unittest
from pathlib import Path

from mesh.link import build_link, https_open
from mesh.tlscert import ensure_cert, local_names


class TlsTests(unittest.TestCase):
    def test_certificate_lists_local_names(self):
        names = local_names()
        self.assertIn("localhost", names)
        self.assertTrue(any(name.endswith(".local") for name in names), names)

    def test_generated_certificate_has_san_and_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            cert, key, created = ensure_cert(Path(tmp))
            self.assertTrue(created)
            self.assertTrue(cert.exists() and key.exists())
            text = subprocess.run(["openssl", "x509", "-in", str(cert), "-noout", "-text"],
                                  capture_output=True, text=True).stdout
            self.assertIn("Subject Alternative Name", text)
            self.assertIn("IP Address:", text)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile=str(cert), keyfile=str(key))

    def test_second_call_reuses_certificate(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, _, created = ensure_cert(Path(tmp))
            stamp = first.stat().st_mtime_ns
            _, _, created_again = ensure_cert(Path(tmp))
            self.assertTrue(created)
            self.assertFalse(created_again)
            self.assertEqual(first.stat().st_mtime_ns, stamp)

    def test_link_uses_https_when_asked(self):
        self.assertEqual(build_link("10.0.0.5", 8765, "/diag", "https"),
                         "https://10.0.0.5:8765/diag")

    def test_plain_port_is_not_tls(self):
        self.assertFalse(https_open("127.0.0.1", 9, timeout=0.3))


if __name__ == "__main__":
    unittest.main()
