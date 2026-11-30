from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import review_backup


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BackupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.reports = root / "reports"
        self.music = root / "music"
        self.dest = root / "backup"
        self.reports.mkdir()
        self.music.mkdir()
        self.dictionary = root / "reading_overrides.tsv"
        self.dictionary.write_text("飛沫\tしぶき\n", encoding="utf-8")
        self.files: dict[str, Path] = {}
        for name in ("alpha", "beta"):
            lrc = (self.music if name == "beta" else self.reports) / f"{name}.lrc"  # beta's LRC lives outside the report folder
            lrc.write_bytes(f"[00:01.00]{name}\n".encode())
            report = self.reports / f"{name}.align-report.json"
            report.write_text(json.dumps({"output_path": str(lrc)}), encoding="utf-8")
            self.files[name + ".lrc"] = lrc
            self.files[name + ".report"] = report
            for suffix, body in ((".review-edits.json", b"{}"), (".review-decisions.jsonl", b'{"a":1}\n'), (".review-flags.jsonl", b'{"type":"flag"}\n'), (".romaji-overrides.json", b"{}"), (".auto.lrc", b"[00:00.00]x\n")):
                path = self.reports / f"{name}{suffix}"
                path.write_bytes(body)
                self.files[name + suffix] = path
            for backup in (f"{lrc.name}.orig-1234abcd.bak", f"{lrc.name}.pre-s2tw-deadbeef.bak"):
                path = lrc.with_name(backup)
                path.write_bytes(b"old " + name.encode())
                self.files[name + backup] = path
        (self.reports / "unrelated.txt").write_bytes(b"not backed up")
        (self.music / "song.flac").write_bytes(b"audio is not backed up")

    def run_backup(self, day: str, keep_days: int = 30):
        return review_backup.run(self.reports, self.dest, keep_days, self.dictionary, day)

    def manifest(self, day: str) -> dict:
        return json.loads((self.dest / day / "manifest.json").read_text(encoding="utf-8"))

    def test_snapshot_has_every_human_file_a_manifest_and_nothing_else(self) -> None:
        code, stats = self.run_backup("20261130")
        self.assertEqual((code, stats["errors"]), (0, []))
        manifest = self.manifest("20261130")
        self.assertEqual(manifest["created_by"], "review_backup.py")
        paths = {item["path"]: item for item in manifest["files"]}
        expected = {"reports/alpha.align-report.json", "reports/beta.align-report.json", "reports/alpha.lrc", "reports/alpha.review-edits.json", "reports/alpha.review-decisions.jsonl",
                    "reports/alpha.review-flags.jsonl", "reports/alpha.romaji-overrides.json", "reports/alpha.auto.lrc", "reports/beta.review-edits.json", "reports/beta.review-flags.jsonl",
                    "reports/alpha.lrc.orig-1234abcd.bak", "reports/alpha.lrc.pre-s2tw-deadbeef.bak", "shared/reading_overrides.tsv"}
        self.assertTrue(expected <= set(paths), expected - set(paths))
        external = [path for path in paths if path.startswith("_external/")]
        self.assertTrue(any(path.endswith("/beta.lrc") for path in external), "an LRC outside the report folder is kept under _external")
        self.assertTrue(any(path.endswith("beta.lrc.orig-1234abcd.bak") for path in external))
        self.assertNotIn("reports/unrelated.txt", paths)
        self.assertFalse(any(path.endswith(".flac") for path in paths))
        for item in manifest["files"]:
            copy = self.dest / "20261130" / item["path"]
            data = copy.read_bytes()
            self.assertEqual((item["size"], item["sha256"]), (len(data), sha(data)), item["path"])
            self.assertEqual(sha(Path(item["source"]).read_bytes()), item["sha256"])
        self.assertEqual(stats["copied"], len(manifest["files"]))
        self.assertEqual(stats["linked"], 0)
        self.assertFalse((self.dest / "20261130" / review_backup.TMP_MARK).exists())
        self.assertEqual([p.name for p in self.dest.iterdir() if ".tmp-" in p.name], [])

    def test_sources_are_never_modified(self) -> None:
        before = {name: (path.read_bytes(), path.stat().st_mtime_ns) for name, path in self.files.items()}
        names_before = sorted(os.listdir(self.reports)) + sorted(os.listdir(self.music))
        self.run_backup("20261130")
        self.run_backup("20261201")
        self.assertEqual(before, {name: (path.read_bytes(), path.stat().st_mtime_ns) for name, path in self.files.items()})
        self.assertEqual(names_before, sorted(os.listdir(self.reports)) + sorted(os.listdir(self.music)))

    def test_second_run_copies_nothing_and_every_snapshot_is_complete(self) -> None:
        _code, first = self.run_backup("20261130")
        code, second = self.run_backup("20261201")
        self.assertEqual((code, second["copied"], second["linked"]), (0, 0, first["files"]))
        self.assertEqual(sorted(item["path"] for item in self.manifest("20261130")["files"]), sorted(item["path"] for item in self.manifest("20261201")["files"]))
        for item in self.manifest("20261201")["files"]:
            self.assertEqual(sha((self.dest / "20261201" / item["path"]).read_bytes()), item["sha256"])
        same = self.dest / "20261130" / "reports" / "alpha.lrc", self.dest / "20261201" / "reports" / "alpha.lrc"
        self.assertEqual(os.stat(same[0]).st_ino, os.stat(same[1]).st_ino, "an unchanged file is a hard link, not a second copy")
        code, again = self.run_backup("20261201")  # the same day again
        self.assertEqual((code, again["copied"]), (0, 0))
        self.assertEqual([p.name for p in sorted(self.dest.iterdir()) if p.is_dir()], ["20261130", "20261201"])

    def test_an_edit_copies_only_that_file_and_the_old_snapshot_keeps_the_old_text(self) -> None:
        self.run_backup("20261130")
        old = self.files["alpha.lrc"].read_bytes()
        self.files["alpha.lrc"].write_bytes(b"[00:01.10]alpha edited\n")
        self.files["beta.review-flags.jsonl"].write_bytes(b'{"type":"flag"}\n{"type":"resolve"}\n')
        code, stats = self.run_backup("20261201")
        self.assertEqual((code, stats["copied"]), (0, 2))
        changed = [item["path"] for item in self.manifest("20261201")["files"] if item["status"] == "copied"]
        self.assertEqual(sorted(changed), ["reports/alpha.lrc", "reports/beta.review-flags.jsonl"])
        self.assertEqual((self.dest / "20261130" / "reports" / "alpha.lrc").read_bytes(), old)
        self.assertEqual((self.dest / "20261201" / "reports" / "alpha.lrc").read_bytes(), b"[00:01.10]alpha edited\n")
        self.assertNotEqual(os.stat(self.dest / "20261130" / "reports" / "alpha.lrc").st_ino, os.stat(self.dest / "20261201" / "reports" / "alpha.lrc").st_ino)

    def test_prune_removes_only_old_snapshots_of_this_script_and_keeps_the_newest(self) -> None:
        foreign = self.dest / "20200101"
        foreign.mkdir(parents=True)
        (foreign / "keep.txt").write_text("not ours", encoding="utf-8")
        other = self.dest / "20200102"
        other.mkdir()
        (other / "manifest.json").write_text(json.dumps({"created_by": "something else", "files": []}), encoding="utf-8")
        for day in ("20261001", "20261020", "20261101", "20261129"):
            self.run_backup(day, keep_days=3650)
        code, stats = self.run_backup("20261130", keep_days=30)
        self.assertEqual((code, stats["pruned"]), (0, ["20261001", "20261020"]))
        self.assertEqual(sorted(p.name for p in self.dest.iterdir() if p.is_dir()), ["20200101", "20200102", "20261101", "20261129", "20261130"])
        self.assertTrue((foreign / "keep.txt").exists())
        # a hard-linked file of a pruned snapshot is still readable from the newer ones
        self.assertEqual((self.dest / "20261130" / "reports" / "alpha.lrc").read_bytes(), self.files["alpha.lrc"].read_bytes())
        code, stats = self.run_backup("20270601", keep_days=30)  # long after: the newest of the old ones is the previous run, never the current
        self.assertEqual(code, 0)
        self.assertTrue((self.dest / "20270601" / "manifest.json").exists())
        self.assertEqual(sorted(p.name for p in self.dest.iterdir() if p.is_dir() and p.name.startswith("2026")), [])

    def test_the_newest_snapshot_survives_even_when_it_is_old(self) -> None:
        self.run_backup("20250101")
        review_backup.prune(self.dest, 30, __import__("datetime").datetime(2026, 11, 30))
        self.assertTrue((self.dest / "20250101" / "manifest.json").exists())

    def test_failures_exit_nonzero_and_leave_earlier_snapshots(self) -> None:
        self.run_backup("20261130")
        (self.reports / "broken.align-report.json").write_text("{not json", encoding="utf-8")
        code, stats = self.run_backup("20261201")
        self.assertEqual(code, 1)
        self.assertTrue(any("broken.align-report.json" in text for text in stats["errors"]))
        self.assertTrue((self.dest / "20261130" / "manifest.json").exists())
        file_as_dest = Path(self.temp.name) / "a-file"
        file_as_dest.write_bytes(b"x")
        self.assertEqual(review_backup.run(self.reports, file_as_dest, 30, None, "20261201")[0], 1)
        self.assertEqual(review_backup.run(Path(self.temp.name) / "nope", self.dest, 30, None, "20261201")[0], 1)

    def unreadable(self, *paths):
        """Make ``review_backup._read`` fail for these source files (the process cannot really lock a file it owns on every platform)."""
        real = review_backup._read
        blocked = {str(Path(os.path.abspath(path))) for path in paths}
        def fake(path):
            if str(path) in blocked:
                raise PermissionError(13, "locked by another process")
            return real(path)
        patcher = mock.patch.object(review_backup, "_read", fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return patcher

    def entry(self, day: str, path: str) -> dict:
        return next(item for item in self.manifest(day)["files"] if item["path"] == path)

    def test_same_day_rerun_with_an_unreadable_file_keeps_the_earlier_copy(self) -> None:
        self.run_backup("20261130")
        old = (self.dest / "20261130" / "reports" / "alpha.lrc").read_bytes()
        self.files["alpha.lrc"].write_bytes(b"[00:01.10]alpha v2\n")
        self.assertEqual(self.run_backup("20261130")[0], 0)  # the same day again picks up v2
        v2 = (self.dest / "20261130" / "reports" / "alpha.lrc").read_bytes()
        self.assertEqual(v2, b"[00:01.10]alpha v2\n")
        self.files["alpha.lrc"].write_bytes(b"[00:01.20]alpha v3\n")
        self.unreadable(self.files["alpha.lrc"])
        code, stats = self.run_backup("20261130")
        self.assertEqual((code, stats["kept"]), (1, 1))
        self.assertTrue(any("cannot read" in text and "alpha.lrc" in text for text in stats["errors"]))
        kept = self.entry("20261130", "reports/alpha.lrc")
        self.assertEqual((kept["status"], kept["sha256"], kept["size"]), ("kept-previous", sha(v2), len(v2)))
        self.assertIn("locked by another process", kept["error"])
        self.assertEqual((self.dest / "20261130" / "reports" / "alpha.lrc").read_bytes(), v2, "the same-day snapshot still holds v2")
        self.assertNotEqual(v2, old)
        self.assertEqual(sorted(p.name for p in self.dest.iterdir() if p.is_dir()), ["20261130"], "no temp or replaced folder is left")
        self.assertTrue(all(item["status"] != "missing-error" for item in self.manifest("20261130")["files"]))

    def test_unreadable_file_with_no_previous_copy_is_recorded_as_missing_error(self) -> None:
        self.unreadable(self.files["beta.review-edits.json"])
        code, stats = self.run_backup("20261130")
        self.assertEqual((code, stats["kept"]), (1, 0))
        item = self.entry("20261130", "reports/beta.review-edits.json")
        self.assertEqual((item["status"], item["sha256"]), ("missing-error", None))
        self.assertFalse((self.dest / "20261130" / "reports" / "beta.review-edits.json").exists())
        # a day later it still fails: still recorded, never silently absent
        code, _stats = self.run_backup("20261201")
        self.assertEqual((code, self.entry("20261201", "reports/beta.review-edits.json")["status"]), (1, "missing-error"))

    def test_a_file_failing_every_day_keeps_its_last_good_copy_through_pruning(self) -> None:
        for day in ("20261001", "20261002"):
            self.run_backup(day, keep_days=7)
        good = (self.dest / "20261002" / "reports" / "alpha.lrc").read_bytes()
        self.files["alpha.lrc"].write_bytes(b"[00:01.30]changed after the last good run\n")
        self.unreadable(self.files["alpha.lrc"])
        for day in ("20261010", "20261020", "20261105", "20261130"):
            code, stats = self.run_backup(day, keep_days=7)
            self.assertEqual(code, 1)
            self.assertEqual(self.entry(day, "reports/alpha.lrc")["status"], "kept-previous")
            self.assertEqual((self.dest / day / "reports" / "alpha.lrc").read_bytes(), good)
        self.assertTrue((self.dest / "20261130" / "manifest.json").exists())
        # the last snapshot that wrote a copy of it is protected from pruning even though it is older than keep-days
        self.assertTrue((self.dest / "20261002" / "manifest.json").exists())
        self.assertEqual(sorted(p.name for p in self.dest.iterdir() if p.is_dir()), ["20261002", "20261130"])
        # if the carried copy ever goes missing from the newest snapshot, the protected one is what is left
        self.assertEqual((self.dest / "20261002" / "reports" / "alpha.lrc").read_bytes(), good)
        # once the file reads again the next snapshot takes it and the old one can age out
        self.files["alpha.lrc"].write_bytes(b"[00:01.40]fresh\n")
        mock.patch.stopall()
        code, _stats = self.run_backup("20261201", keep_days=7)
        self.assertEqual(code, 0)
        self.assertEqual(self.entry("20261201", "reports/alpha.lrc")["status"], "copied")
        self.assertEqual(sorted(p.name for p in self.dest.iterdir() if p.is_dir()), ["20261130", "20261201"])

    def test_unreadable_report_keeps_its_lrc_from_the_previous_snapshot(self) -> None:
        self.run_backup("20261130")
        text = self.files["alpha.report"].read_bytes()
        self.files["alpha.report"].write_bytes(b"{not json")
        code, stats = self.run_backup("20261201")
        self.assertEqual(code, 1)
        for path in ("reports/alpha.lrc", "reports/alpha.lrc.orig-1234abcd.bak"):
            self.assertEqual(self.entry("20261201", path)["status"], "kept-previous", path)
            self.assertTrue((self.dest / "20261201" / path).is_file())
        self.files["alpha.report"].write_bytes(text)

    def test_missing_lrc_is_a_warning_not_a_failure(self) -> None:
        self.files["alpha.lrc"].unlink()
        code, stats = self.run_backup("20261130")
        self.assertEqual(code, 0)
        self.assertTrue(any("alpha.align-report.json" in text and "LRC not found" in text for text in stats["warnings"]))
        self.assertIn("LRC not found", " ".join(self.manifest("20261130")["warnings"]))

    def test_cli_exit_codes_log_and_no_console(self) -> None:
        flags = 0x08000000 if os.name == "nt" else 0
        base = [sys.executable, "-X", "utf8", str(SCRIPTS / "review_backup.py"), "--report-dir", str(self.reports), "--dest", str(self.dest), "--reading-dict", str(self.dictionary)]
        done = subprocess.run(base, capture_output=True, text=True, encoding="utf-8", creationflags=flags, stdin=subprocess.DEVNULL, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        log = (self.dest / "review_backup.log").read_text(encoding="utf-8")
        self.assertRegex(log, r"OK \{.*\"copied\": \d+")
        bad = subprocess.run([*base[:-2], "--keep-days", "0", "--reading-dict", str(self.dictionary)], capture_output=True, text=True, creationflags=flags, stdin=subprocess.DEVNULL, timeout=60)
        self.assertEqual(bad.returncode, 2)
        missing = subprocess.run([sys.executable, str(SCRIPTS / "review_backup.py"), "--report-dir", str(Path(self.temp.name) / "nope"), "--dest", str(self.dest)],
                                 capture_output=True, text=True, creationflags=flags, stdin=subprocess.DEVNULL, timeout=60)
        self.assertEqual(missing.returncode, 1)

    def test_runs_without_stdout_like_pythonw(self) -> None:
        original = sys.stdout
        sys.stdout = None
        try:
            self.assertEqual(review_backup.main(["--report-dir", str(self.reports), "--dest", str(self.dest), "--reading-dict", str(self.dictionary)]), 0)
        finally:
            sys.stdout = original
        self.assertTrue((self.dest / "review_backup.log").exists())


if __name__ == "__main__":
    unittest.main()
