import json
import tempfile
import unittest
from pathlib import Path

import backfill_ruby_romaji as B


def _report(rows):
    return {"assignments": [
        {"entry": n, "romaji_display": old, "romaji_display_text": text, "other": n} for n, text, old in rows
    ]}


class BackfillRubyRomajiTests(unittest.TestCase):
    ROWS = [
        (1, "足早(あしばや)に歩く", "ashibaya ashibaya ni aruku"),
        (2, "君(きみ)と未来へ", "kimi kimi to mirai e"),
        (3, "夢の中で", "yume no naka de"),
        (4, "愛(ラララ)が", "ai rarara ga"),
    ]

    def _write(self, directory, name="a-1.align-report.json", rows=None):
        path = Path(directory) / name
        path.write_text(json.dumps(_report(rows or self.ROWS), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def test_dry_run_prints_old_and_new_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory)
            before = path.read_bytes()
            lines = []
            result = B.backfill_report(path, False, None, out=lines.append)
            self.assertEqual(result, "would-write:2")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(lines), 2)
            self.assertIn("ashibaya ashibaya ni aruku -> a shiba ya ni aruku", lines[0])
            self.assertIn("kimi kimi to mirai e -> kimi to mirai e", lines[1])

    def test_apply_changes_only_ruby_rows_and_backs_up(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory)
            backup = Path(directory) / "bk"
            original = path.read_bytes()
            self.assertEqual(B.backfill_report(path, True, backup, out=lambda _: None), "wrote:2")
            self.assertEqual((backup / path.name).read_bytes(), original)
            rows = {r["entry"]: r for r in json.loads(path.read_text(encoding="utf-8"))["assignments"]}
            self.assertEqual(rows[1]["romaji_display"], "a shiba ya ni aruku")
            self.assertEqual(rows[2]["romaji_display"], "kimi to mirai e")
            self.assertEqual(rows[3]["romaji_display"], "yume no naka de")  # no bracket: untouched
            self.assertEqual(rows[4]["romaji_display"], "ai rarara ga")  # echo bracket: reading unchanged
            self.assertEqual(rows[1]["other"], 1)
            self.assertEqual(B.backfill_report(path, False, None, out=lambda _: None), "skip:nothing")

    def test_edited_entry_is_never_touched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory)
            (Path(directory) / "a-1.review-edits.json").write_text(
                json.dumps({"edits": [{"entry": 1, "before_cs": 1, "after_cs": 2}]}), encoding="utf-8")
            self.assertEqual(B.backfill_report(path, True, Path(directory) / "bk", out=lambda _: None), "wrote:1")
            rows = {r["entry"]: r for r in json.loads(path.read_text(encoding="utf-8"))["assignments"]}
            self.assertEqual(rows[1]["romaji_display"], "ashibaya ashibaya ni aruku")
            self.assertEqual(rows[2]["romaji_display"], "kimi to mirai e")

    def test_hand_typed_romaji_line_is_never_touched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory)
            overrides = B.review_server._romaji_overrides_path(path)
            overrides.write_text(json.dumps({"lines": {"君(きみ)と未来へ": "kimi to mirai e!"}}), encoding="utf-8")
            self.assertEqual(B.backfill_report(path, False, None, out=lambda _: None), "would-write:1")


if __name__ == "__main__":
    unittest.main()
