import os
import pathlib
import subprocess
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parent


class ReviewBatchExportPageTests(unittest.TestCase):
    def test_batch_export_page_scenarios(self) -> None:
        flags = 0x08000000 | 0x00004000 if os.name == "nt" else 0
        result = subprocess.run(["node", str(SCRIPTS / "test_review_batch_export.js")], capture_output=True, text=True, encoding="utf-8", creationflags=flags, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("review batch export tests: PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
