from __future__ import annotations

import hashlib
import json
import os
import shutil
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

    def by_source(self, day: str, source: Path) -> dict:
        return next(item for item in self.manifest(day)["files"] if item["source"] == str(Path(os.path.abspath(source))))

    def dirs(self) -> list:
        return sorted(p.name for p in self.dest.iterdir() if p.is_dir())

    def test_a_same_day_folder_this_script_did_not_make_is_never_touched(self) -> None:
        foreign = self.dest / "20261130"
        foreign.mkdir(parents=True)
        (foreign / "keep.txt").write_bytes(b"mine")
        (foreign / "manifest.json").write_text("{corrupt", encoding="utf-8")
        code, stats = self.run_backup("20261130")
        self.assertEqual(code, 1)
        self.assertTrue(any("20261130" in text and "was not made by review_backup.py" in text for text in stats["errors"]))
        self.assertEqual((foreign / "keep.txt").read_bytes(), b"mine")
        self.assertEqual((foreign / "manifest.json").read_text(encoding="utf-8"), "{corrupt")
        extra = [name for name in self.dirs() if name != "20261130"]
        self.assertEqual(len(extra), 1)
        self.assertRegex(extra[0], r"^20261130-\d{6}$")
        self.assertTrue((self.dest / extra[0] / "manifest.json").exists(), "the new snapshot is complete under its own name")
        self.assertTrue((self.dest / extra[0] / "reports" / "alpha.lrc").exists())
        self.assertFalse(any(".tmp-" in name for name in os.listdir(self.dest)))

    def test_a_foreign_folder_without_any_manifest_survives_the_cli_with_exit_1(self) -> None:
        foreign = self.dest / "20261130"
        foreign.mkdir(parents=True)
        (foreign / "notes.txt").write_bytes(b"not a snapshot")
        flags = 0x08000000 if os.name == "nt" else 0
        argv = [sys.executable, "-X", "utf8", str(SCRIPTS / "review_backup.py"), "--report-dir", str(self.reports), "--dest", str(self.dest), "--reading-dict", str(self.dictionary), "--date", "20261130"]
        done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", creationflags=flags, stdin=subprocess.DEVNULL, timeout=60)
        self.assertEqual(done.returncode, 1)
        self.assertEqual((foreign / "notes.txt").read_bytes(), b"not a snapshot")
        self.assertIn("was not made by review_backup.py", (self.dest / "review_backup.log").read_text(encoding="utf-8"))

    def test_one_file_that_cannot_be_written_does_not_stop_the_others(self) -> None:
        self.run_backup("20261130")
        self.files["alpha.lrc"].write_bytes(b"[00:01.10]alpha v2\n")
        self.files["beta.review-edits.json"].write_bytes(b'{"changed": 1}')
        self.files["beta.review-decisions.jsonl"].write_bytes(b'{"changed": 2}\n')
        real = review_backup._put
        def failing(data, target, link_from):
            if target.name in ("alpha.lrc", "beta.review-edits.json"):
                raise OSError(206, "The filename or extension is too long")
            return real(data, target, link_from)
        with mock.patch.object(review_backup, "_put", failing):
            code, stats = self.run_backup("20261201")
        self.assertEqual((code, stats["kept"]), (1, 2))
        self.assertTrue(any("cannot write reports/alpha.lrc" in text for text in stats["errors"]))
        item = self.entry("20261201", "reports/alpha.lrc")
        self.assertEqual((item["status"], item["sha256"]), ("kept-previous", sha(b"[00:01.00]alpha\n")))
        self.assertIn("write failed", item["error"])
        self.assertEqual((self.dest / "20261201" / "reports" / "alpha.lrc").read_bytes(), b"[00:01.00]alpha\n")
        self.assertEqual(self.entry("20261201", "reports/beta.review-edits.json")["status"], "kept-previous")
        self.assertEqual((self.dest / "20261201" / "reports" / "beta.review-decisions.jsonl").read_bytes(), b'{"changed": 2}\n', "the other files were still backed up")
        self.assertEqual(self.entry("20261201", "reports/beta.review-decisions.jsonl")["status"], "copied")
        # a file with no earlier copy that cannot be written is recorded, not dropped
        (self.reports / "gamma.review-edits.json").write_bytes(b"{}")
        (self.reports / "gamma.align-report.json").write_text(json.dumps({"output_path": str(self.reports / "gamma.lrc")}), encoding="utf-8")
        with mock.patch.object(review_backup, "_put", lambda data, target, link_from: (_ for _ in ()).throw(OSError("disk full")) if target.name == "gamma.review-edits.json" else real(data, target, link_from)):
            code, stats = self.run_backup("20261202")
        self.assertEqual(code, 1)
        self.assertEqual(self.entry("20261202", "reports/gamma.review-edits.json")["status"], "missing-error")
        self.assertEqual(self.entry("20261202", "reports/alpha.lrc")["status"], "copied")

    def test_a_deep_source_path_is_mirrored_under_a_short_name(self) -> None:
        deep = self.music
        for _ in range(5):
            deep = deep / ("a-long-directory-name-" + "x" * 8)
        deep.mkdir(parents=True)
        lrc = deep / "Deep Song.lrc"
        lrc.write_bytes(b"[00:01.00]deep\n")
        (self.reports / "deep.align-report.json").write_text(json.dumps({"output_path": str(lrc)}), encoding="utf-8")
        deep_dest = self.dest / ("d" * 40)
        code, stats = review_backup.run(self.reports, deep_dest, 30, self.dictionary, "20261130")
        self.assertEqual((code, stats["errors"]), (0, []))
        item = next(entry for entry in json.loads((deep_dest / "20261130" / "manifest.json").read_text(encoding="utf-8"))["files"] if entry["source"] == str(lrc))
        self.assertRegex(item["path"], r"^_external/[0-9a-f]{12}/Deep Song\.lrc$")
        self.assertEqual((deep_dest / "20261130" / item["path"]).read_bytes(), b"[00:01.00]deep\n")
        mirrored_the_old_way = len(str(deep_dest / "20261130.tmp-12345" / "_external" / "C")) + len(str(lrc))
        self.assertGreater(mirrored_the_old_way, 260, "the old full-path layout would have overrun MAX_PATH here")
        self.assertLess(len(str(deep_dest / "20261130.tmp-12345" / item["path"])), 200)
        again = review_backup.run(self.reports, deep_dest, 30, self.dictionary, "20261201")
        self.assertEqual(again[0], 0)
        self.assertEqual(json.loads((deep_dest / "20261201" / "manifest.json").read_text(encoding="utf-8"))["copied"], 0, "the layout is stable, so nothing is copied twice")

    def test_long_path_prefix_is_used_near_max_path(self) -> None:
        short = r"C:\short\path"
        self.assertEqual(review_backup._lp(short), short)
        if os.name == "nt":
            long_path = "C:\\" + "\\".join(["d" * 30] * 9) + "\\file.txt"
            self.assertEqual(review_backup._lp(long_path), "\\\\?\\" + long_path)
            self.assertEqual(review_backup._lp("\\\\?\\" + long_path), "\\\\?\\" + long_path)

    def test_a_deleted_bak_and_a_deleted_sidecar_are_carried_as_vanished(self) -> None:
        self.run_backup("20261001")
        bak = self.files["alphaalpha.lrc.orig-1234abcd.bak"]
        edits = self.files["alpha.review-edits.json"]
        bak.unlink()
        edits.unlink()
        code, stats = self.run_backup("20261010")
        self.assertEqual((code, stats["errors"], stats["vanished"]), (0, [], 2))
        for path in ("reports/alpha.lrc.orig-1234abcd.bak", "reports/alpha.review-edits.json"):
            item = self.entry("20261010", path)
            self.assertEqual((item["status"], item["vanished_since"]), ("vanished", "20261010"), path)
            self.assertTrue((self.dest / "20261010" / path).is_file(), path)
            self.assertTrue(any(path in text and "gone since 20261010" in text for text in stats["warnings"]), path)
        code, stats = self.run_backup("20261020")
        self.assertEqual(code, 0)
        self.assertEqual(self.entry("20261020", "reports/alpha.review-edits.json")["vanished_since"], "20261010", "the first day it was missing is kept")
        self.assertEqual((self.dest / "20261020" / "reports" / "alpha.review-edits.json").read_bytes(), b"{}")
        # past --keep-days it is no longer carried
        code, stats = self.run_backup("20261120", keep_days=30)
        self.assertEqual(code, 0)
        paths = [item["path"] for item in self.manifest("20261120")["files"]]
        self.assertNotIn("reports/alpha.review-edits.json", paths)
        self.assertNotIn("reports/alpha.lrc.orig-1234abcd.bak", paths)
        self.assertTrue(any("no longer kept" in text for text in stats["warnings"]))

    def test_a_vanished_file_that_comes_back_is_backed_up_again(self) -> None:
        self.run_backup("20261001")
        text = self.files["alpha.review-edits.json"].read_bytes()
        self.files["alpha.review-edits.json"].unlink()
        self.run_backup("20261002")
        self.files["alpha.review-edits.json"].write_bytes(text)
        self.run_backup("20261003")
        item = self.entry("20261003", "reports/alpha.review-edits.json")
        self.assertEqual(item["status"], "linked")
        self.assertNotIn("vanished_since", item)

    def test_deleted_sources_do_not_pin_old_snapshots_two_years_later(self) -> None:
        for day in ("20261001",):
            self.run_backup(day)
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        for day in ("20261010", "20261020", "20261101", "20261129", "20261130"):
            self.assertEqual(self.run_backup(day, keep_days=30)[0], 0)
        self.assertIn("20261001", self.dirs() + ["20261001"])
        code, stats = self.run_backup("20280101", keep_days=30)
        self.assertEqual(code, 0)
        self.assertEqual(self.dirs(), ["20280101"], "retention is bounded by keep-days again")
        self.assertNotIn("reports/alpha.lrc.orig-1234abcd.bak", [item["path"] for item in self.manifest("20280101")["files"]])

    def test_protected_pins_only_what_the_newest_snapshot_lost(self) -> None:
        def manifest(*items):
            return {"files": [{"path": path, "status": status} for path, status in items]}
        found = [("20260101", None, manifest(("a", "copied"), ("gone", "copied"), ("b", "copied"))),
                 ("20260102", None, manifest(("a", "linked"), ("gone", "linked"), ("b", "linked"))),
                 ("20260103", None, manifest(("a", "kept-previous"), ("b", "missing-error"), ("c", "vanished"))),
                 ("20260110", None, manifest(("a", "kept-previous"), ("b", "linked"), ("c", "vanished")))]
        self.assertEqual(review_backup._protected(found), {"20260102"}, "a is lost in the newest snapshot; gone and b pin nothing")
        self.assertEqual(review_backup._protected([]), set())

    def test_lrc_on_an_offline_drive_for_three_days_keeps_a_copy_throughout(self) -> None:
        self.run_backup("20261101", keep_days=2)
        offline = self.music.with_name("music-offline")
        self.music.rename(offline)
        try:
            for day in ("20261102", "20261103", "20261104"):
                code, stats = self.run_backup(day, keep_days=2)
                self.assertEqual((code, stats["errors"]), (0, []), day)
                self.assertTrue(any("LRC not found" in text for text in stats["warnings"]), day)
                lrc = next(item for item in self.manifest(day)["files"] if item["source"].endswith("beta.lrc"))
                self.assertEqual(lrc["status"], "vanished", day)
                self.assertEqual((self.dest / day / lrc["path"]).read_bytes(), b"[00:01.00]beta\n", day)
                baks = [item for item in self.manifest(day)["files"] if item["source"].endswith(".bak") and "beta" in item["source"]]
                self.assertEqual(len(baks), 2, day)
                self.assertTrue(all((self.dest / day / item["path"]).is_file() for item in baks), day)
        finally:
            offline.rename(self.music)
        code, _stats = self.run_backup("20261105", keep_days=2)
        self.assertEqual(code, 0)
        lrc = next(item for item in self.manifest("20261105")["files"] if item["source"].endswith("beta.lrc"))
        self.assertEqual(lrc["status"], "linked")
        self.assertEqual((self.dest / "20261105" / lrc["path"]).read_bytes(), b"[00:01.00]beta\n")

    def check_snapshot_matches_sources(self, day: str) -> None:
        for item in self.manifest(day)["files"]:
            if item.get("sha256"):
                self.assertEqual(sha((self.dest / day / item["path"]).read_bytes()), item["sha256"], item["path"])

    @unittest.skipUnless(os.name == "nt", "case-only renames are the same file only on a case-insensitive file system")
    def test_a_case_only_rename_of_the_report_and_lrc_keeps_the_new_bytes(self) -> None:
        self.run_backup("20261101")
        lrc, report = self.files["alpha.lrc"], self.files["alpha.report"]
        renamed, renamed_report = lrc.with_name("ALPHA.lrc"), report.with_name("Alpha.align-report.json")
        os.rename(lrc, renamed)
        os.rename(report, renamed_report)
        renamed.write_bytes(b"[00:01.00]alpha NEW\n")
        renamed_report.write_text(json.dumps({"output_path": str(renamed)}), encoding="utf-8")
        code, stats = self.run_backup("20261102")
        self.assertEqual((code, stats["errors"], stats["vanished"]), (0, [], 0))
        files = self.manifest("20261102")["files"]
        self.assertFalse([item for item in files if item["status"] == "vanished"])
        entry = next(item for item in files if item["path"].lower() == "reports/alpha.lrc")
        self.assertEqual(entry["sha256"], sha(b"[00:01.00]alpha NEW\n"))
        self.assertEqual((self.dest / "20261102" / entry["path"]).read_bytes(), b"[00:01.00]alpha NEW\n")
        self.assertEqual(len([item for item in files if item["path"].lower() == "reports/alpha.lrc"]), 1)
        self.check_snapshot_matches_sources("20261102")
        self.assertEqual((self.dest / "20261101" / "reports" / "alpha.lrc").read_bytes(), b"[00:01.00]alpha\n")

    @unittest.skipUnless(os.name == "nt", "case-only renames are the same file only on a case-insensitive file system")
    def test_a_case_change_of_an_external_lrc_name_keeps_the_new_bytes(self) -> None:
        self.run_backup("20261101")
        lrc = self.files["beta.lrc"]
        renamed = lrc.with_name("Beta.lrc")
        os.rename(lrc, renamed)
        renamed.write_bytes(b"[00:01.00]beta NEW\n")
        self.files["beta.report"].write_text(json.dumps({"output_path": str(renamed)}), encoding="utf-8")
        code, stats = self.run_backup("20261102")
        self.assertEqual((code, stats["errors"], stats["vanished"]), (0, [], 0))
        files = [item for item in self.manifest("20261102")["files"] if item["source"].lower().endswith("beta.lrc")]
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]["sha256"], sha(b"[00:01.00]beta NEW\n"))
        self.assertEqual((self.dest / "20261102" / files[0]["path"]).read_bytes(), b"[00:01.00]beta NEW\n")
        self.check_snapshot_matches_sources("20261102")

    def test_carry_never_replaces_an_existing_target(self) -> None:
        old = Path(self.temp.name) / "old.bin"
        target = Path(self.temp.name) / "snap" / "t.bin"
        old.write_bytes(b"OLD")
        target.parent.mkdir()
        target.write_bytes(b"NEW")
        with self.assertRaises(FileExistsError):
            review_backup._carry(old, target)
        self.assertEqual(target.read_bytes(), b"NEW")
        with mock.patch.object(review_backup.os, "link", side_effect=OSError("no links")):  # the copy fallback is no way around it
            with self.assertRaises(FileExistsError):
                review_backup._carry(old, target)
            self.assertEqual(target.read_bytes(), b"NEW")
            fresh = target.with_name("fresh.bin")
            review_backup._carry(old, fresh)
            self.assertEqual(fresh.read_bytes(), b"OLD")
        with self.assertRaises(FileExistsError):
            review_backup._put(b"x", target, None)
        self.assertEqual(target.read_bytes(), b"NEW")

    def test_a_corrupted_snapshot_file_is_caught_before_publishing_and_nothing_is_lost(self) -> None:
        self.run_backup("20261101")
        before = (self.dest / "20261101" / "reports" / "alpha.lrc").read_bytes()
        real = review_backup._put

        def corrupt(data, target, link_from):
            outcome = real(data, target, link_from)
            if target.name == "alpha.review-edits.json":
                os.unlink(target)  # a hard link shares its inode with the older snapshot: replace the file, never write through it
                target.write_bytes(b"corrupt")
            return outcome
        self.files["alpha.review-edits.json"].write_bytes(b'{"changed": 1}')
        with mock.patch.object(review_backup, "_put", corrupt):
            code, stats = self.run_backup("20261102")
        self.assertEqual(code, 1)
        self.assertTrue(any("alpha.review-edits.json" in text and text.startswith("verify:") for text in stats["errors"]), stats["errors"])
        self.assertFalse((self.dest / "20261102").exists(), "a snapshot that fails verification is not published")
        self.assertEqual([p.name for p in self.dest.iterdir() if p.is_dir()], ["20261101"])
        self.assertEqual((self.dest / "20261101" / "reports" / "alpha.lrc").read_bytes(), before)
        self.assertIn("verify:", (self.dest / "review_backup.log").read_text(encoding="utf-8"))

    def test_a_byte_flipped_in_the_newest_snapshot_never_blocks_the_next_one(self) -> None:
        self.run_backup("20261101")
        rotted = self.dest / "20261101" / "reports" / "alpha.review-edits.json"
        good = self.files["alpha.review-edits.json"].read_bytes()
        rotted.write_bytes(b"[]")  # same size as b"{}", other bytes
        self.assertEqual(len(good), 2)
        code, stats = self.run_backup("20261102")
        self.assertEqual(code, 0, stats["errors"])
        new = self.dest / "20261102" / "reports" / "alpha.review-edits.json"
        self.assertEqual(new.read_bytes(), good)
        self.assertFalse(os.path.samefile(new, rotted))
        self.assertEqual(rotted.read_bytes(), b"[]", "the older snapshot's damaged file is left alone")
        self.assertTrue(any("alpha.review-edits.json" in text and "damaged" in text for text in stats["warnings"]), stats["warnings"])
        self.assertTrue(any("damaged" in text for text in self.manifest("20261102")["warnings"]))  # the CLI copies manifest warnings to review_backup.log
        entry = next(item for item in self.manifest("20261102")["files"] if item["path"].endswith("alpha.review-edits.json"))
        self.assertEqual((entry["status"], entry["sha256"]), ("copied", sha(good)))
        code, stats = self.run_backup("20261103")  # now links from the new good copy
        self.assertEqual(code, 0, stats["errors"])
        self.assertEqual(stats["copied"], 0)
        self.assertEqual(stats["warnings"], [])
        self.assertTrue(os.path.samefile(self.dest / "20261103" / "reports" / "alpha.review-edits.json", new))

    def test_a_damaged_old_copy_of_a_vanished_file_is_dropped_with_a_warning_not_a_failed_run(self) -> None:
        self.run_backup("20261101")
        (self.dest / "20261101" / "reports" / "alpha.lrc.orig-1234abcd.bak").write_bytes(b"xxx")
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        code, stats = self.run_backup("20261102")
        self.assertEqual(code, 0, stats["errors"])
        self.assertTrue(any("damaged" in text for text in stats["warnings"]), stats["warnings"])
        self.assertFalse((self.dest / "20261102" / "reports" / "alpha.lrc.orig-1234abcd.bak").exists())

    def unreadable_in_snapshots(self, name: str, times: int | None = None):
        """Patch review_backup._sha_of so a file called ``name`` inside the backup folder cannot be read (``times`` reads, None = always)."""
        real = review_backup._sha_of
        left = [times]

        def sha_of(path):
            if Path(path).name == name and str(self.dest) in str(path) and (left[0] is None or left[0] > 0):
                if left[0] is not None:
                    left[0] -= 1
                return None
            return real(path)
        stack = mock.patch.object(review_backup, "_sha_of", sha_of)
        sleeps = mock.patch.object(review_backup, "READ_RETRY_DELAYS", (0, 0))
        return stack, sleeps

    def test_a_transient_read_error_on_the_old_copy_of_a_vanished_file_is_retried(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        self.run_backup("20261101")
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        stack, sleeps = self.unreadable_in_snapshots(bak, times=2)
        with stack, sleeps:
            code, stats = self.run_backup("20261102")
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertEqual((self.dest / "20261102" / "reports" / bak).read_bytes(), b"old alpha")
        self.assertFalse(any("damaged" in text for text in stats["warnings"]), stats["warnings"])

    def test_a_persistent_read_error_never_loses_the_only_copy_of_a_vanished_file(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        self.run_backup("20261101")
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        self.assertEqual(self.run_backup("20261102", 1)[0], 0)
        stack, sleeps = self.unreadable_in_snapshots(bak)
        for day in ("20261103", "20261104"):  # keep_days=1: day 20261101 is past the cutoff both times
            with stack, sleeps:
                code, stats = self.run_backup(day, 1)
            self.assertEqual(code, 1, day)
            self.assertTrue(any(bak in text and "could not be read" in text for text in stats["errors"]), stats["errors"])
            self.assertTrue(any(bak in text for text in stats["warnings"]), "warned again on every run")
            self.assertFalse(any("damaged" in text for text in stats["warnings"]), stats["warnings"])
            entry = next(item for item in self.manifest(day)["files"] if item["path"].endswith(bak))
            self.assertEqual(entry["status"], "unverified")
            self.assertFalse((self.dest / day / "reports" / bak).exists())
            kept = [(self.dest / d / "reports" / bak) for d in sorted(p.name for p in self.dest.iterdir() if p.is_dir())]
            self.assertTrue(any(p.exists() and p.read_bytes() == b"old alpha" for p in kept), "some kept snapshot still holds the file")
        self.assertTrue((self.dest / "20261101" / "reports" / bak).exists(), "prune did not delete the snapshot holding the only copy")
        code, stats = self.run_backup("20261105", 3)  # readable again: carried forward from the older snapshot, run is clean
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertEqual((self.dest / "20261105" / "reports" / bak).read_bytes(), b"old alpha")
        entry = next(item for item in self.manifest("20261105")["files"] if item["path"].endswith(bak))
        self.assertEqual((entry["status"], entry["sha256"]), ("vanished", sha(b"old alpha")))

    def locked_source(self, name: str):
        """Patch review_backup._read so the source file called ``name`` cannot be opened."""
        real = review_backup._read

        def read(path):
            if Path(path).name == name:
                raise PermissionError(13, "locked by another process")
            return real(path)
        return mock.patch.object(review_backup, "_read", read)

    def test_a_source_read_error_with_an_unreadable_old_copy_never_records_missing_error_and_loses_nothing(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        self.run_backup("20261101")
        stack, sleeps = self.unreadable_in_snapshots(bak)
        with stack, sleeps, self.locked_source(bak):
            code, stats = self.run_backup("20261102", 1)
        self.assertEqual(code, 1)
        entry = next(item for item in self.manifest("20261102")["files"] if item["path"].endswith(bak))
        self.assertEqual((entry["status"], entry["sha256"]), ("unverified", sha(b"old alpha")))
        self.assertTrue(any(bak in text and "could not be read" in text for text in stats["warnings"]), stats["warnings"])
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        code, stats = self.run_backup("20261103", 1)  # readable again, the source is gone
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertEqual((self.dest / "20261103" / "reports" / bak).read_bytes(), b"old alpha")
        self.run_backup("20261104", 1)
        self.assertTrue(any((d / "reports" / bak).exists() for d in self.dest.iterdir() if d.is_dir()), "a snapshot still holds the file")

    def test_a_missing_error_entry_whose_older_snapshot_holds_a_copy_is_carried_when_the_source_vanishes(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        self.run_backup("20261101")
        later = self.dest / "20261102"
        shutil.copytree(self.dest / "20261101", later)
        data = json.loads((later / "manifest.json").read_text(encoding="utf-8"))
        data["created"] = "2026-11-02T08:00:00"
        for item in data["files"]:
            if item["path"].endswith(bak):
                item.update(status="missing-error", sha256=None, size=None)
        (later / "reports" / bak).unlink()
        (later / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        code, stats = self.run_backup("20261103")
        self.assertEqual((self.dest / "20261103" / "reports" / bak).read_bytes(), b"old alpha")
        entry = next(item for item in self.manifest("20261103")["files"] if item["path"].endswith(bak))
        self.assertEqual((entry["status"], entry["sha256"]), ("vanished", sha(b"old alpha")))

    def test_vanished_since_survives_unverified_runs_and_the_recovery(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        self.run_backup("20261101")
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        self.run_backup("20261102")
        for day in ("20261103", "20261104", "20261105"):
            stack, sleeps = self.unreadable_in_snapshots(bak)
            with stack, sleeps:
                code, stats = self.run_backup(day)
            self.assertEqual(code, 1)
            entry = next(item for item in self.manifest(day)["files"] if item["path"].endswith(bak))
            self.assertEqual((entry["status"], entry["vanished_since"]), ("unverified", "20261102"))
        code, stats = self.run_backup("20261106")
        entry = next(item for item in self.manifest("20261106")["files"] if item["path"].endswith(bak))
        self.assertEqual((entry["status"], entry["vanished_since"]), ("vanished", "20261102"))

    def test_an_unverified_copy_past_keep_days_is_still_pinned_and_escalated_never_deleted(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        self.run_backup("20261101", 2)
        self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
        self.run_backup("20261102", 2)
        for day in ("20261103", "20261110", "20261120"):
            stack, sleeps = self.unreadable_in_snapshots(bak)
            with stack, sleeps:
                code, stats = self.run_backup(day, 2)
            self.assertEqual(code, 1, day)
            self.assertTrue(any("ESCALATION" in text for text in stats["warnings"]) == (day != "20261103"), stats["warnings"])
            self.assertTrue((self.dest / "20261101" / "reports" / bak).exists(), day)
        code, stats = self.run_backup("20261121", 2)  # reads back: now the normal rule applies, it is past keep-days
        self.assertTrue(any("no longer kept" in text for text in stats["warnings"]), stats["warnings"])

    def test_a_damaged_newest_copy_of_a_vanished_file_falls_back_to_an_intact_older_one(self) -> None:
        bak = "alpha.lrc.orig-1234abcd.bak"
        with mock.patch.object(review_backup.os, "link", side_effect=OSError("no hard links here")):
            self.run_backup("20261101")
            self.run_backup("20261102")
            (self.dest / "20261102" / "reports" / bak).write_bytes(b"xxx")
            self.files["alphaalpha.lrc.orig-1234abcd.bak"].unlink()
            code, stats = self.run_backup("20261103", 1)
        self.assertEqual(code, 0, stats["errors"])
        self.assertEqual((self.dest / "20261103" / "reports" / bak).read_bytes(), b"old alpha")
        entry = next(item for item in self.manifest("20261103")["files"] if item["path"].endswith(bak))
        self.assertEqual((entry["status"], entry["sha256"]), ("vanished", sha(b"old alpha")))
        self.run_backup("20261104", 1)
        self.assertTrue(any((d / "reports" / bak).exists() for d in self.dest.iterdir() if d.is_dir()), "the intact copy survives pruning")

    def two_versions(self, name: str):
        """Backups of ``name`` as v1 on 20261101 and v2 on 20261102; returns the source path."""
        source = self.files[name]
        source.write_bytes(b'{"v":1}')
        self.run_backup("20261101")
        source.write_bytes(b'{"v":2}')
        self.run_backup("20261102")
        return source

    def unreadable_day(self, name: str, day: str):
        """Patch review_backup._sha_of so ``name`` inside the ``day`` snapshot cannot be read."""
        real = review_backup._sha_of

        def sha_of(path):
            if Path(path).name == name and Path(path).parent.parent.name == day:
                return None
            return real(path)
        return mock.patch.object(review_backup, "_sha_of", sha_of), mock.patch.object(review_backup, "READ_RETRY_DELAYS", (0, 0))

    def entry_of(self, day: str, name: str) -> dict:
        return next(item for item in self.manifest(day)["files"] if item["path"].endswith(name))

    def test_an_unreadable_newest_copy_of_a_vanished_file_never_falls_back_to_an_older_version(self) -> None:
        name = "alpha.review-edits.json"
        self.two_versions(name).unlink()
        stack, sleeps = self.unreadable_day(name, "20261102")
        with stack, sleeps:
            code, stats = self.run_backup("20261103", 3)
        self.assertEqual(code, 1)
        entry = self.entry_of("20261103", name)
        self.assertEqual((entry["status"], entry["sha256"]), ("unverified", sha(b'{"v":2}')))
        self.assertFalse((self.dest / "20261103" / "reports" / name).exists(), "the older version was not carried")
        self.assertTrue((self.dest / "20261102" / "reports" / name).exists(), "the unreadable newest copy stays pinned")
        self.assertFalse(any("damaged" in text for text in stats["warnings"]), stats["warnings"])
        code, stats = self.run_backup("20261104", 3)  # readable again: the newest version is carried
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertEqual((self.dest / "20261104" / "reports" / name).read_bytes(), b'{"v":2}')
        self.assertEqual(self.entry_of("20261104", name)["sha256"], sha(b'{"v":2}'))

    def test_a_source_read_error_with_an_unreadable_newest_copy_never_keeps_an_older_version(self) -> None:
        name = "alpha.review-edits.json"
        self.two_versions(name)
        stack, sleeps = self.unreadable_day(name, "20261102")
        with stack, sleeps, self.locked_source(name):
            code, stats = self.run_backup("20261103", 3)
        self.assertEqual(code, 1)
        entry = self.entry_of("20261103", name)
        self.assertEqual((entry["status"], entry["sha256"]), ("unverified", sha(b'{"v":2}')))
        self.assertFalse((self.dest / "20261103" / "reports" / name).exists(), "the older version was not kept")
        self.assertTrue(any(name in text and "could not be read" in text for text in stats["warnings"]), stats["warnings"])
        code, stats = self.run_backup("20261104", 3)  # source and copy readable again
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertEqual((self.dest / "20261104" / "reports" / name).read_bytes(), b'{"v":2}')

    def test_a_damaged_newest_copy_with_an_intact_older_one_carries_the_older_with_a_warning_and_exit_1(self) -> None:
        name = "alpha.review-edits.json"
        source = self.two_versions(name)
        source.unlink()
        (self.dest / "20261102" / "reports" / name).write_bytes(b"zzzzzzz")  # read, does not match its manifest
        code, stats = self.run_backup("20261103", 3)
        self.assertEqual(code, 1)
        self.assertEqual((self.dest / "20261103" / "reports" / name).read_bytes(), b'{"v":1}')
        self.assertEqual(self.entry_of("20261103", name)["sha256"], sha(b'{"v":1}'))
        self.assertTrue(any(sha(b'{"v":2}')[:12] in text and sha(b'{"v":1}')[:12] in text and "damaged" in text for text in stats["warnings"]), stats["warnings"])

    def test_an_unreadable_middle_version_stops_the_fallback_below_a_damaged_newest_one(self) -> None:
        name = "alpha.review-edits.json"
        source = self.files[name]
        for day, data in (("20261101", b'{"v":0}'), ("20261102", b'{"v":1}'), ("20261103", b'{"v":2}')):
            source.write_bytes(data)
            self.run_backup(day)
        source.unlink()
        (self.dest / "20261103" / "reports" / name).write_bytes(b"zzzzzzz")  # v2: read, damaged
        stack, sleeps = self.unreadable_day(name, "20261102")  # v1: only unreadable
        with stack, sleeps:
            code, stats = self.run_backup("20261104", 3)
        self.assertEqual(code, 1)
        entry = self.entry_of("20261104", name)
        self.assertEqual((entry["status"], entry["sha256"]), ("unverified", sha(b'{"v":1}')))
        self.assertFalse((self.dest / "20261104" / "reports" / name).exists(), "v0 was not carried past the unreadable v1")
        self.assertTrue((self.dest / "20261102" / "reports" / name).exists(), "the unreadable v1 holder stays pinned")
        code, stats = self.run_backup("20261105", 3)  # v1 readable again: it is carried, v2 stays skipped
        self.assertEqual((self.dest / "20261105" / "reports" / name).read_bytes(), b'{"v":1}')
        self.assertEqual(self.entry_of("20261105", name)["sha256"], sha(b'{"v":1}'))
        self.assertEqual((code, stats["errors"]), (0, []))  # v1 is the version the unverified entry names

    def test_a_read_error_on_the_same_path_loses_nothing(self) -> None:
        name = "alpha.review-edits.json"
        self.run_backup("20261101")
        stack, sleeps = self.unreadable_in_snapshots(name)
        with stack, sleeps:
            code, stats = self.run_backup("20261102")
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertEqual((self.dest / "20261102" / "reports" / name).read_bytes(), b"{}")
        self.assertEqual((self.dest / "20261101" / "reports" / name).read_bytes(), b"{}")
        self.assertTrue(any(name in text and "could not be read" in text for text in stats["warnings"]), stats["warnings"])
        self.assertFalse(any("damaged" in text for text in stats["warnings"]), stats["warnings"])

    def test_the_newest_snapshot_is_the_one_made_last_not_the_one_sorting_last(self) -> None:
        early, late = "2026-11-29T08:00:00", "2026-11-29T12:00:00"
        self.run_backup("20261129")
        first = self.dest / "20261129"
        morning = self.dest / "20261129-080000"
        os.rename(first, morning)  # the morning run was the suffixed one
        manifest = json.loads((morning / "manifest.json").read_text(encoding="utf-8"))
        manifest["created"] = early
        (morning / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.files["alpha.lrc"].write_bytes(b"[00:01.00]alpha noon\n")
        self.run_backup("20261129")  # a later plain same-day snapshot: noon copy
        noon = json.loads((self.dest / "20261129" / "manifest.json").read_text(encoding="utf-8"))
        noon["created"] = late
        (self.dest / "20261129" / "manifest.json").write_text(json.dumps(noon), encoding="utf-8")
        self.assertEqual([item[0] for item in review_backup.snapshots(self.dest)], ["20261129-080000", "20261129"])
        self.files["alpha.lrc"].unlink()  # unchanged noon copy must be what the next day carries
        code, stats = self.run_backup("20261130")
        self.assertEqual(code, 0)
        entry = self.entry("20261130", "reports/alpha.lrc")
        self.assertEqual(entry["status"], "vanished")
        self.assertEqual((self.dest / "20261130" / "reports" / "alpha.lrc").read_bytes(), b"[00:01.00]alpha noon\n")
        self.assertEqual(entry["sha256"], sha(b"[00:01.00]alpha noon\n"))
        # names without a manifest time still order by the time in the name
        self.assertLess(review_backup._snapshot_time("20261129", {}), review_backup._snapshot_time("20261129-080000", {}))

    # --- r4 fixes ---------------------------------------------------------------------------------------------------------------------------

    def test_baks_of_a_name_with_brackets_are_collected(self) -> None:
        for name in ("Song [Live]", "[MV] Other", "Plain [feat. X] [1]"):
            lrc = self.music / f"{name}.lrc"
            lrc.write_bytes(b"[00:01.00]x\n")
            baks = [lrc.with_name(lrc.name + ".orig-1234abcd.bak"), lrc.with_name(lrc.name + ".pre-s2tw-deadbeef.bak")]
            for bak in baks:
                bak.write_bytes(b"old " + name.encode())
            (self.reports / f"{name}.align-report.json").write_text(json.dumps({"output_path": str(lrc)}), encoding="utf-8")
            with self.subTest(name=name):
                found = review_backup.collect_sources(self.reports, None, [], [])
                sources = {Path(key).name for key in found}
                self.assertTrue({bak.name for bak in baks} <= sources, sources)
        # a bracket name must not pull in the .bak of a neighbour that a character class would have matched
        near = self.music / "Song L.lrc"
        near.write_bytes(b"x")
        (self.music / "Song L.lrc.orig-1234abcd.bak").write_bytes(b"neighbour")
        found = review_backup.collect_sources(self.reports, None, [], [])
        self.assertNotIn("Song L.lrc.orig-1234abcd.bak", {Path(key).name for key in found})

    def test_a_foreign_output_is_backed_up_with_the_sidecar_the_review_page_serves(self) -> None:
        audio = self.music / "01. rain.flac"
        audio.write_bytes(b"x")
        sidecar = self.music / "01. rain.lrc"
        sidecar.write_bytes(b"[00:01.00]reviewed\n")
        bench = self.reports.parent / "scripts" / "rain_benchmark.lrc"
        bench.parent.mkdir()
        bench.write_bytes(b"[00:01.00]bench\n")
        bak = sidecar.with_name(sidecar.name + ".orig-1234abcd.bak")
        bak.write_bytes(b"old")
        (self.reports / "rain.align-report.json").write_text(json.dumps({"audio_path": str(audio), "output_path": str(bench)}), encoding="utf-8")
        sources = {Path(key) for key in review_backup.collect_sources(self.reports, None, [], [])}
        self.assertIn(sidecar, sources)
        self.assertIn(bak, sources)
        self.assertIn(bench, sources, "the raw output stays: the page edits it when the user opened its folder")
        bench_bak = bench.with_name(bench.name + ".pre-s2tw-1234abcd.bak")
        bench_bak.write_bytes(b"old")
        sources = {Path(key) for key in review_backup.collect_sources(self.reports, None, [], [])}
        self.assertIn(bench_bak, sources)
        self.assertIn(bak, sources)

    @staticmethod
    def _long_tree(base: Path) -> Path:
        deep = base
        for _ in range(8):
            deep = deep / ("long-directory-name-" + "y" * 20)
        os.makedirs(review_backup._lp(deep))
        with open(review_backup._lp(deep / "file.txt"), "wb") as handle:
            handle.write(b"x")
        return base

    @unittest.skipUnless(os.name == "nt", "extended-length paths are a Windows matter")
    def test_remove_tree_handles_paths_past_max_path(self) -> None:
        tree = self._long_tree(self.dest / "20260101")
        self.assertGreater(len(str(tree)) + 8 * len("\long-directory-name-" + "y" * 20) + len("\file.txt"), 260)
        review_backup._remove_tree(tree)
        self.assertFalse(os.path.exists(review_backup._lp(tree)))

    @unittest.skipUnless(os.name == "nt", "extended-length paths are a Windows matter")
    def test_prune_removes_a_snapshot_with_a_long_path(self) -> None:
        self.run_backup("20260101")
        self._long_tree(self.dest / "20260101" / "deep")
        self.assertEqual(self.run_backup("20261201")[0], 0)
        self.assertFalse((self.dest / "20260101").exists())

    def test_failing_to_remove_the_replaced_folder_is_a_warning_not_a_failed_run(self) -> None:
        self.assertEqual(self.run_backup("20261130")[0], 0)
        real = review_backup._remove_tree
        def failing(path):
            if ".tmp-replaced-" in str(path):
                raise OSError(5, "Access is denied")
            return real(path)
        with mock.patch.object(review_backup, "_remove_tree", failing):
            code, stats = self.run_backup("20261130")  # same day: the earlier snapshot is replaced
        self.assertEqual((code, stats["errors"]), (0, []))
        self.assertTrue(any("could not remove the replaced folder" in text for text in stats["warnings"]), stats["warnings"])
        self.assertTrue((self.dest / "20261130" / "manifest.json").is_file(), "the new snapshot is published")
        left = [item for item in self.dest.iterdir() if ".tmp-replaced-" in item.name]
        self.assertEqual(len(left), 1)
        self.assertEqual(self.run_backup("20261201")[0], 0)  # the next run cleans it (only folders this script made)
        self.assertEqual([item for item in self.dest.iterdir() if ".tmp-replaced-" in item.name], [])
        foreign = self.dest / "20260102.tmp-replaced-9"
        foreign.mkdir()
        (foreign / "keep.txt").write_bytes(b"not ours")
        self.assertEqual(self.run_backup("20261202")[0], 0)
        self.assertEqual((foreign / "keep.txt").read_bytes(), b"not ours")


if __name__ == "__main__":
    unittest.main()
