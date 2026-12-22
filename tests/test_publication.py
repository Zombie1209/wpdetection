"""Privacy and browser-stream regression checks; no ML dependencies needed."""
import contextlib
import importlib.util
import io
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import zipfile

from tools.sanitize_checkpoint import sanitize_checkpoint

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("detector_for_tests", ROOT / "detector_app.py")
detector = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"cv2": types.ModuleType("cv2")}):
    spec.loader.exec_module(detector)


class CheckpointPrivacy(unittest.TestCase):
    def test_paths_removed_storage_preserved_and_repeat_is_noop(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            metadata = {"model": "/home/trainer/project/weights/base.pt", "epoch": 44}
            with zipfile.ZipFile(checkpoint, "w") as archive:
                archive.writestr("model/data.pkl", pickle.dumps(metadata, protocol=2))
                archive.writestr("model/data/0", b"\x00\x01\xfftensor storage")
            self.assertEqual(sanitize_checkpoint(checkpoint), 1)
            with zipfile.ZipFile(checkpoint) as archive:
                cleaned = pickle.loads(archive.read("model/data.pkl"))  # Test-created dictionary only.
                self.assertEqual(cleaned, {"model": "./weights/base.pt", "epoch": 44})
                self.assertEqual(archive.read("model/data/0"), b"\x00\x01\xfftensor storage")
            before = checkpoint.read_bytes()
            self.assertEqual(sanitize_checkpoint(checkpoint), 0)
            self.assertEqual(checkpoint.read_bytes(), before)

    def test_unsupported_protocol_leaves_original_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            with zipfile.ZipFile(checkpoint, "w") as archive:
                archive.writestr("model/data.pkl", pickle.dumps({"model": "example"}, protocol=4))
            before = checkpoint.read_bytes()
            with self.assertRaises(ValueError):
                sanitize_checkpoint(checkpoint)
            self.assertEqual(checkpoint.read_bytes(), before)


class BrowserPrivacy(unittest.TestCase):
    def test_default_binds_loopback_clears_stale_frame_and_disables_cache(self):
        detector.Web.jpg = b"previous session"
        server = detector.Web.start(0)
        try:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            url = "http://127.0.0.1:%d/snap" % server.server_address[1]
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with self.assertRaises(urllib.error.HTTPError) as error:
                opener.open(url, timeout=3)
            self.assertEqual(error.exception.code, 503)
            error.exception.close()
            detector.Web.jpg = b"current frame"
            with opener.open(url, timeout=3) as response:
                self.assertEqual(response.read(), b"current frame")
                self.assertEqual(response.headers["Cache-Control"], "no-store")
        finally:
            server.shutdown()
            server.server_close()
            detector.Web.jpg = None

    def test_command_line_exposes_network_opt_in(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["detector_app.py", "--help"]):
            with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as result:
                detector.main()
        self.assertEqual(result.exception.code, 0)
        self.assertIn("--web-host", output.getvalue())


if __name__ == "__main__":
    unittest.main()
