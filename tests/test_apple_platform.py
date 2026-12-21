"""Fast unit tests for Apple platform adaptation and cross-platform safety."""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molsol import platform_utils
from tools import build_macos_app


class PlatformUtilsTest(unittest.TestCase):
    def test_invalid_device_rejected(self):
        with self.assertRaises(ValueError):
            platform_utils.resolve_device("tpu")

    def test_cpu_always_resolves_to_cpu(self):
        self.assertEqual(platform_utils.resolve_device("cpu"), ("cpu", "cpu"))

    def test_auto_stays_cpu_when_no_cuda(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(platform_utils.resolve_device("auto"), ("cpu", "cpu"))

    def test_explicit_mps_routes_tabicl_to_cpu_for_parity(self):
        with mock.patch.object(platform_utils, "mps_available", return_value=True), \
             mock.patch.object(platform_utils, "mps_possibly_faulty", return_value=False):
            self.assertEqual(platform_utils.resolve_device("mps"), ("mps", "cpu"))

    def test_explicit_mps_warns_on_virtual_mac(self):
        with mock.patch.object(platform_utils, "mps_available", return_value=True), \
             mock.patch.object(platform_utils, "mps_possibly_faulty", return_value=True):
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(platform_utils.resolve_device("mps"), ("mps", "cpu"))

    def test_explicit_mps_errors_when_unavailable(self):
        with mock.patch.object(platform_utils, "mps_available", return_value=False):
            with self.assertRaises(RuntimeError):
                platform_utils.resolve_device("mps")

    def test_font_stack_and_save_dir(self):
        fonts = platform_utils.ui_font_families()
        if sys.platform == "darwin":
            self.assertIn("PingFang SC", fonts)
        elif sys.platform == "win32":
            self.assertIn("Microsoft YaHei UI", fonts)
        self.assertTrue(platform_utils.default_save_dir().is_dir())

    def test_recommended_cpu_threads_bounded(self):
        n = platform_utils.recommended_cpu_threads()
        self.assertGreaterEqual(n, 1)
        self.assertLessEqual(n, 8)

    def test_cli_accepts_mps_choice(self):
        r = subprocess.run(
            [sys.executable, "-m", "molsol.cli", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("mps", r.stdout)

    def test_model_dir_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, MOLASTRIA_MODEL_DIR=tmp)
            r = subprocess.run(
                [sys.executable, "-c", "from molsol.common import MODEL_DIR; print(MODEL_DIR)"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(Path(r.stdout.strip()).resolve(), Path(tmp).resolve())


class MacOSBundleTest(unittest.TestCase):
    def test_info_plist_metadata(self):
        plist = build_macos_app.make_info_plist("1.1.0")
        self.assertEqual(plist["CFBundleIdentifier"], "ai.molastria.chemicalai")
        self.assertEqual(plist["LSMinimumSystemVersion"], "14.0")
        self.assertTrue(plist["NSHighResolutionCapable"])

    @unittest.skipUnless(sys.platform == "darwin", "macOS bundle build requires darwin")
    def test_build_app_in_tempdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "MolAstria.app"
            out = build_macos_app.build_app(dest, Path(sys.executable), sign=True, overwrite=True)
            self.assertTrue((out / "Contents" / "Info.plist").is_file())
            self.assertTrue((out / "Contents" / "Resources" / "MolAstria.icns").is_file())
            launcher = out / "Contents" / "MacOS" / "MolAstria"
            self.assertTrue(launcher.is_file() and os.access(launcher, os.X_OK))
            with (out / "Contents" / "Info.plist").open("rb") as f:
                parsed = plistlib.load(f)
            self.assertEqual(parsed["CFBundleExecutable"], "MolAstria")
            subprocess.run(["codesign", "--verify", "--deep", "--strict", str(out)], check=True)


if __name__ == "__main__":
    unittest.main()
