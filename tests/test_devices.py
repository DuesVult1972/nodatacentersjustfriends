"""Device identity (mesh/devices.py) and how it feeds the spike test (2026-11-21)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15"
IPAD = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"


class IdentifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.environ["NODATACENTERSJUSTFRIENDS_SIGNATURES"] = os.path.join(self.tmp, "sigs.jsonl")
        import importlib

        import mesh.devices as d
        self.d = importlib.reload(d)

    def test_m4_ipad_is_picked_out_and_tested_higher(self):
        r = self.d.identify({"ua": IPAD, "touch": 5, "w": 834, "h": 1210, "dpr": 2, "gpu": {"webgpu": True}})
        self.assertEqual(r["candidates"], ["iPad Pro 11-inch (M4)", "iPad Pro 11-inch (M5)"])
        self.assertEqual(r["confidence"], "narrowed")
        phone = self.d.identify({"ua": IPHONE, "w": 414, "h": 896, "dpr": 2, "gpu": {"webgpu": True}})
        self.assertEqual(phone["label"], "iPhone 11")         # XR can't run iOS 26 (no WebGPU)
        self.assertGreater(r["prior_mb"], 3 * phone["prior_mb"])
        self.assertLessEqual(phone["prior_mb"], 620)          # ~15% of 4 GB: below the 579 MB kill seen

    def test_ipad_landscape_and_ua(self):
        r = self.d.identify({"ua": IPAD, "touch": 5, "w": 1180, "h": 820, "dpr": 2})
        self.assertIn("iPad Air 11-inch (M2)", r["candidates"])
        self.assertEqual(r["platform"], "ipad")
        mac = self.d.identify({"ua": IPAD, "touch": 0, "w": 1512, "h": 982, "dpr": 2})
        self.assertEqual(mac["platform"], "mac")               # a real Mac is not an iPad

    def test_android_and_pc_are_never_looked_up(self):
        a = self.d.identify({"ua": "Mozilla/5.0 (Linux; Android 14; Pixel 8) Mobile", "cores": 8,
                             "memory_gb": 8, "gpu": {"webgpu": True, "description": "Mali-G715"}})
        self.assertEqual(a["confidence"], "reported")
        self.assertEqual(a["label"], "Android phone · Mali-G715")
        self.assertIn("at least 8 GB memory (browser's figure)", a["facts"])
        pc = self.d.identify({"ua": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "cores": 16})
        self.assertEqual(pc["label"], "Windows computer")
        self.assertEqual(pc["prior_mb"], self.d.DEFAULT_TEST_MB)

    def test_reported_gpu_names(self):
        g = self.d.reported_gpu
        self.assertEqual(g({"webgl_renderer": "ANGLE (Apple, ANGLE Metal Renderer: Apple M3, Unspecified Version)"}), "Apple M3")
        self.assertEqual(g({"webgl_renderer": "ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Direct3D11 vs_5_0 ps_5_0, D3D11)"}), "NVIDIA GeForce RTX 3060")
        self.assertEqual(g({"webgl_renderer": "Adreno (TM) 650"}), "Adreno (TM) 650")
        self.assertEqual(g({"webgl_renderer": "Apple GPU", "gpu": {"vendor": "apple", "architecture": "common-3"}}), "apple common-3")
        mac = self.d.identify({"ua": "Mozilla/5.0 (Macintosh)", "memory_gb": 16,
                               "webgl_renderer": "ANGLE (Apple, ANGLE Metal Renderer: Apple M3, Unspecified Version)"})
        self.assertEqual(mac["label"], "Mac · Apple M3")
        self.assertEqual(mac["prior_mb"], 4096)

    def test_unknown_iphone_says_so(self):
        r = self.d.identify({"ua": IPHONE, "w": 320, "h": 693, "dpr": 3})    # Display Zoom
        self.assertEqual(r["confidence"], "unknown")
        self.assertEqual(r["prior_mb"], self.d.DEFAULT_IOS_TEST_MB)

    def test_confirmed_signature_wins(self):
        sig = {"ua": IPAD, "touch": 5, "w": 820, "h": 1180, "dpr": 2,
               "gpu": {"webgpu": True, "features": ["shader-f16"]}}
        self.assertEqual(self.d.identify(sig)["confidence"], "narrowed")
        self.d.confirm(sig, "iPad Air 11-inch (M2)")
        r = self.d.identify(sig)
        self.assertEqual((r["label"], r["confidence"], r["chip"]), ("iPad Air 11-inch (M2)", "confirmed", "M2"))
        other = dict(sig, gpu={"webgpu": True, "features": []})               # different signature
        self.assertEqual(self.d.identify(other)["confidence"], "narrowed")

    def test_gpu_score_splits_candidates_once_calibrated(self):
        # two confirmed devices give the score scale; then a 390x844 phone with an
        # A15-class score is not offered as an iPhone 12 (A14)
        self.d.confirm({"ua": IPHONE, "w": 414, "h": 896, "dpr": 2, "gpu_score": 100}, "iPhone 11")          # tier 1.0
        self.d.confirm({"ua": IPHONE, "w": 393, "h": 852, "dpr": 3, "gpu_score": 230, "x": 1}, "iPhone 15")  # tier 2.3
        r = self.d.identify({"ua": IPHONE, "w": 390, "h": 844, "dpr": 3, "gpu_score": 200, "gpu": {"webgpu": True}})
        self.assertNotIn("iPhone 12", r["candidates"])
        self.assertIn("iPhone 14", r["candidates"])
        self.assertIn("GPU timing", r["how"])

    def test_kind_key_separates_models(self):
        a = self.d.kind_key("ios", {"confidence": "exact", "label": "iPhone 11"})
        b = self.d.kind_key("ios", {"confidence": "narrowed", "chip": "M4 or M5", "ram_gb": 8, "label": "x"})
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("ios|"))


class NamingTest(unittest.TestCase):
    def test_names_never_guess(self):
        from mesh.fleet import model_name
        self.assertEqual(model_name("iphone", "414x896@2", IPHONE), "iPhone")     # XR or 11: not exact
        self.assertEqual(model_name("ipad", "834x1112@2", IPAD), "iPad Air (3rd gen)")
        self.assertEqual(model_name("android", "412x915@2.6", "Android"), "Android phone")
        self.assertEqual(model_name("Butch's Pixel", "", ""), "Butch's Pixel")


if __name__ == "__main__":
    unittest.main()


class DiscreteCardTest(unittest.TestCase):
    """11-21: a named desktop card starts its memory test near its own memory size."""

    def test_big_card_starts_high_laptop_chip_stays_careful(self):
        from mesh.devices import identify
        win = {"ua": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0 Safari/537.36",
               "platform": "Win32", "memory": 8, "cores": 16}
        a4500 = identify(dict(win, webgl_renderer="ANGLE (NVIDIA, NVIDIA RTX A4500 (0x00002232) Direct3D11 vs_5_0 ps_5_0, D3D11)"))
        self.assertEqual(a4500["vram_gb"], 20)
        self.assertEqual(a4500["prior_mb"], 16384)                 # 80% of 20 GB
        r4090 = identify(dict(win, webgl_renderer="ANGLE (NVIDIA, NVIDIA GeForce RTX 4090 Direct3D11 vs_5_0 ps_5_0, D3D11)"))
        self.assertEqual(r4090["prior_mb"], 16384)                 # capped at 16 GB
        iris = identify(dict(win, webgl_renderer="ANGLE (Intel, Intel(R) Iris(R) Xe Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)"))
        self.assertNotIn("vram_gb", iris)
        self.assertLessEqual(iris["prior_mb"], 4096)

