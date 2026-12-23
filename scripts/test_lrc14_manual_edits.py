from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stderr
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import archive_stale_reports
import auto_lrc
import split_patch
import lyrics_io
import lrc_manual_edits
import lrc_publication
import r2_pipeline


class ManualEditTests(unittest.TestCase):
    def test_publish_callback_runs_after_lrc_and_before_report(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lrc = root / "song.lrc"
            report = root / "song.align-report.json"
            events: list[object] = []

            def write_lrc(path: Path) -> None:
                path.write_bytes(b"\xef\xbb\xbf[00:01.00]line\r\n")
                events.append(("lrc", path.read_bytes()))

            def on_lrc(digest: str) -> None:
                events.append(("hash", digest))

            def write_report(path: Path) -> None:
                events.append("report")
                path.write_text(json.dumps({"ok": True}), encoding="utf-8")

            lrc_publication.publish_pair(
                lrc, report, write_lrc, write_report, on_lrc_staged=on_lrc
            )
            self.assertEqual(events[0][0], "lrc")
            self.assertEqual(events[1][0], "hash")
            self.assertEqual(events[1][1], hashlib.sha256(lrc.read_bytes()).hexdigest())
            self.assertEqual(events[2], "report")

    def _run_lyrics(self, root: Path, *, overwrite: bool = False, discard: bool = False) -> tuple[Path, Path, object]:
        audio = root / "song.flac"
        lyrics = root / "song.lyrics.txt"
        output = root / "song.lrc"
        reports = root / "reports"
        audio.write_bytes(b"fake flac")
        lyrics.write_text("[00:01.00]line\n", encoding="utf-8")
        argv = [
            str(audio), "--lyrics", str(lyrics), "--output", str(output),
            "--report-dir", str(reports), "--timing-source", "lyrics",
        ]
        if overwrite:
            argv.append("--overwrite")
        if discard:
            argv.append("--discard-manual-edits")
        args = auto_lrc.build_parser().parse_args(argv)
        with (
            split_patch.patch("probe_duration", return_value=2.0),
            mock.patch.object(lyrics_io, "audio_track_labels", return_value=("", "Song")),
        ):
            result = auto_lrc.process_audio(audio, args)
        report, _audit, _template = auto_lrc.report_artifact_paths(audio, output, reports)
        return output, report, result

    def test_process_publishes_hash_and_refuses_before_probe(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, report, _ = self._run_lyrics(root)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["published_lrc_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            original = output.read_bytes()
            output.write_bytes(original.replace(b"line", b"EDIT", 1))
            args = auto_lrc.build_parser().parse_args([
                str(root / "song.flac"), "--lyrics", str(root / "song.lyrics.txt"),
                "--output", str(output), "--report-dir", str(root / "reports"),
                "--timing-source", "lyrics", "--overwrite",
            ])
            with split_patch.patch("probe_duration", side_effect=AssertionError("probe called")):
                with self.assertRaisesRegex(auto_lrc.LrcError, "Manual review edits detected"):
                    auto_lrc.process_audio(root / "song.flac", args)

    def test_auto_artifact_alone_refuses_and_discard_archives_then_replaces(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, report, _ = self._run_lyrics(root)
            original = output.read_bytes()
            auto_path, edits_path = lrc_manual_edits.review_artifact_paths(report)
            auto_path.write_bytes(original)
            output.write_bytes(original.replace(b"line", b"EDIT", 1))
            args = auto_lrc.build_parser().parse_args([
                str(root / "song.flac"), "--lyrics", str(root / "song.lyrics.txt"),
                "--output", str(output), "--report-dir", str(root / "reports"),
                "--timing-source", "lyrics", "--overwrite",
            ])
            with self.assertRaisesRegex(auto_lrc.LrcError, "Manual review edits detected"):
                auto_lrc.process_audio(root / "song.flac", args)
            edits_path.write_text(json.dumps({"schema": 1, "auto_lrc_sha256": hashlib.sha256(original).hexdigest(), "edits": [{"entry": 1}]}), encoding="utf-8")
            edited = output.read_bytes()
            self._run_lyrics(root, overwrite=True, discard=True)
            stem = report.name[:-len(".align-report.json")]
            archives = [path for path in report.parent.glob(stem + ".discarded-*.lrc") if not path.name.endswith(".auto.lrc")]
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0].read_bytes(), edited)
            self.assertTrue(list(report.parent.glob(stem + ".discarded-*.auto.lrc")))
            self.assertTrue(list(report.parent.glob(stem + ".discarded-*.review-edits.json")))
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["published_lrc_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())

    def test_sidecars_of_an_exported_lrc_are_retired_so_the_next_rerun_is_not_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, report, _ = self._run_lyrics(root)
            original = output.read_bytes()
            auto_path, edits_path = lrc_manual_edits.review_artifact_paths(report)
            auto_path.write_bytes(original)
            edits_json = json.dumps({"schema": 1, "auto_lrc_sha256": hashlib.sha256(original).hexdigest(), "edits": [{"entry": 1}]})
            edits_path.write_text(edits_json, encoding="utf-8")
            # LRC still in place: nothing is touched.
            self.assertEqual(lrc_manual_edits.retire_orphaned_review_artifacts(output, report), [])
            self.assertTrue(auto_path.is_file() and edits_path.is_file())
            # Exported and archived: the LRC is gone, the sidecars stay behind.
            output.unlink()
            self._run_lyrics(root, overwrite=False)
            self.assertFalse(auto_path.exists() or edits_path.exists())
            stem = report.name[:-len(".align-report.json")]
            self.assertEqual([path.read_bytes() for path in report.parent.glob(stem + ".orphaned-*.auto.lrc")], [original])
            self.assertEqual([path.read_text(encoding="utf-8") for path in report.parent.glob(stem + ".orphaned-*.review-edits.json")], [edits_json])
            self.assertIsNone(lrc_manual_edits.manual_edit_reason(output, report))
            self._run_lyrics(root, overwrite=True)   # the next --overwrite rerun is not refused
            self.assertTrue(output.is_file())

    def test_probe_run_leaves_orphaned_sidecars_alone(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, report, _ = self._run_lyrics(root)
            auto_path, _edits = lrc_manual_edits.review_artifact_paths(report)
            auto_path.write_bytes(output.read_bytes())
            output.unlink()
            args = auto_lrc.build_parser().parse_args([
                str(root / "song.flac"), "--lyrics", str(root / "song.lyrics.txt"),
                "--output", str(output), "--report-dir", str(root / "reports"),
                "--timing-source", "lyrics", "--probe",
            ])
            with split_patch.patch("probe_duration", return_value=2.0),                     mock.patch.object(lyrics_io, "audio_track_labels", return_value=("", "Song")),                     mock.patch.object(auto_lrc, "DEFAULT_PROBE_DIR", root / "probes"):   # the probe LRC goes into the temp folder, not the repo
                auto_lrc.process_audio(root / "song.flac", args)
            self.assertEqual([path.name.endswith(".probe.lrc") for path in (root / "probes").iterdir()], [True])
            self.assertTrue(auto_path.is_file())
            self.assertEqual(list(report.parent.glob("*.orphaned-*")), [])

    def test_empty_skeleton_and_legacy_report_without_hash_are_not_manual_edits(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "song.lrc"
            report = root / "song.align-report.json"
            output.write_bytes(b"[00:01.00]line\n")
            report.write_text(json.dumps({"assignments": [{"lrc_tag": "00:01.00"}]}), encoding="utf-8")
            self.assertIsNone(lrc_manual_edits.manual_edit_reason(output, report))
            auto_path, edits_path = lrc_manual_edits.review_artifact_paths(report)
            auto_path.write_bytes(output.read_bytes())
            edits_path.write_text(json.dumps({"auto_lrc_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "edits": []}), encoding="utf-8")
            self.assertIsNone(lrc_manual_edits.manual_edit_reason(output, report))

    def test_r2_strips_discard_for_baseline_and_guards_before_backend(self) -> None:
        raw = ["song.flac", "--overwrite", "--discard-manual-edits"]
        baseline = r2_pipeline.prepare_baseline_args(raw, output=Path("b.lrc"), report_dir=Path("br"))
        self.assertNotIn("--discard-manual-edits", baseline)
        self.assertIn("--discard-manual-edits", r2_pipeline.prepare_final_args(raw, Path("evidence.json")))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audio = root / "song.flac"
            output = root / "song.lrc"
            reports = root / "reports"
            audio.write_bytes(b"audio")
            output.write_bytes(b"old")
            report, _a, _t = auto_lrc.report_artifact_paths(audio, output, reports)
            report.write_text(json.dumps({"published_lrc_sha256": "0" * 64}), encoding="utf-8")
            error = io.StringIO()
            with mock.patch.object(r2_pipeline, "_run_backend", side_effect=AssertionError("backend called")), redirect_stderr(error):
                result = r2_pipeline.main(["--work-dir", str(root / "work"), "--", str(audio), "--output", str(output), "--report-dir", str(reports), "--overwrite", "--timing-source", "lyrics"])
            self.assertEqual(result, 2)
            self.assertIn("Manual review edits detected", error.getvalue())

    def test_r2_journal_allows_recovery_path_to_proceed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audio = root / "song.flac"
            output = root / "song.lrc"
            reports = root / "reports"
            audio.write_bytes(b"audio")
            output.write_bytes(b"old")
            report, _a, _t = auto_lrc.report_artifact_paths(audio, output, reports)
            report.write_text(json.dumps({"published_lrc_sha256": "0" * 64}), encoding="utf-8")
            manifest = {"schema": 1, "lrc": str(output.resolve()), "report": str(report.resolve()), "backups": {"lrc": None, "report": None}, "stages": {}}
            lrc_publication.journal_path(report).write_text(json.dumps(manifest), encoding="utf-8")  # a crashed first publication: recovery removes the half-published pair
            with mock.patch.object(r2_pipeline, "_run_backend", return_value=1) as backend:
                result = r2_pipeline.main(["--work-dir", str(root / "work"), "--", str(audio), "--output", str(output), "--report-dir", str(reports), "--overwrite", "--timing-source", "lyrics"])
            self.assertEqual(result, 1)
            backend.assert_called_once()


class OtherIdentityTests(unittest.TestCase):
    """The report name hashes the absolute audio and LRC paths: a moved folder or the sibling .m4a must not lose the guard."""

    LYRICS = "[00:01.00]line number one\n[00:03.00]line number two\n[00:05.00]line number three\n"

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.reports = self.root / "reports"
        default = mock.patch.object(lrc_manual_edits.runtime_paths, "reports_dir", return_value=self.root / "default-reports")
        default.start()
        self.addCleanup(default.stop)

    def _align(self, audio: Path, *flags: str, reports: Path | None = None, lyrics: str | None = None) -> Path:
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"fake audio")
        source = audio.with_suffix(".lyrics.txt")
        source.write_text(lyrics or self.LYRICS, encoding="utf-8")
        args = auto_lrc.build_parser().parse_args([
            str(audio), "--lyrics", str(source), "--report-dir", str(reports or self.reports), "--timing-source", "lyrics", *flags,
        ])
        with (
            split_patch.patch("probe_duration", return_value=9.0),
            mock.patch.object(lyrics_io, "audio_track_labels", return_value=("", "Song")),
        ):
            return auto_lrc.process_audio(audio, args)

    def _report(self, audio: Path, reports: Path | None = None) -> Path:
        return auto_lrc.report_artifact_paths(audio, audio.with_suffix(".lrc"), reports or self.reports)[0]

    def _review_save(self, output: Path, report: Path) -> bytes:
        """What the review page leaves after one saved timing edit."""
        original = output.read_bytes()
        edited = original.replace(b"00:03", b"00:04")
        self.assertNotEqual(edited, original)
        auto_path, edits_path = lrc_manual_edits.review_artifact_paths(report)
        auto_path.write_bytes(original)
        output.write_bytes(edited)
        digest = hashlib.sha256(edited).hexdigest()
        edits_path.write_text(json.dumps({
            "schema": 1, "auto_lrc_sha256": hashlib.sha256(original).hexdigest(),
            "edits": [{"entry": 2, "lrc_sha256_after": digest}], "last_lrc_sha256": digest,
        }), encoding="utf-8")
        return edited

    def _move(self, old: str, new: str) -> None:
        shutil.move(str(self.root / old), str(self.root / new))

    def _copies(self, data: bytes) -> list[Path]:
        return [path for path in self.reports.glob("*.discarded-*.lrc") if path.read_bytes() == data]

    def _refused(self, audio: Path, reason: str) -> None:
        before = audio.with_suffix(".lrc").read_bytes()
        with self.assertRaisesRegex(auto_lrc.LrcError, "Manual review edits detected.*" + reason):
            self._align(audio, "--overwrite")
        self.assertEqual(audio.with_suffix(".lrc").read_bytes(), before)

    def test_moved_folder_with_review_edits_is_refused_and_discard_keeps_a_copy(self) -> None:
        old = self.root / "old" / "song.flac"
        edited = self._review_save(self._align(old), self._report(old))
        self._move("old", "new")
        moved = self.root / "new" / "song.flac"
        self._refused(moved, "saved-in-review-page")
        self._align(moved, "--overwrite", "--discard-manual-edits")
        self.assertEqual(len(self._copies(edited)), 1)
        self.assertNotEqual(moved.with_suffix(".lrc").read_bytes(), edited)
        self._align(moved, "--overwrite")   # the moved song now has its own report: plain reruns go on

    def test_moved_then_edited_again_outside_the_page_is_refused(self) -> None:
        old = self.root / "old" / "song.flac"
        self._review_save(self._align(old), self._report(old))
        self._move("old", "new")
        lrc = self.root / "new" / "song.lrc"
        lrc.write_bytes(lrc.read_bytes().replace(b"00:05", b"00:06"))
        self._refused(lrc.with_suffix(".flac"), "review-edits-present in song--")

    def test_moved_lrc_edited_without_the_review_page_is_refused(self) -> None:
        old = self.root / "old" / "song.flac"
        self._align(old)
        self._move("old", "new")
        lrc = self.root / "new" / "song.lrc"
        lrc.write_bytes(lrc.read_bytes().replace(b"00:05", b"00:06"))
        self._refused(lrc.with_suffix(".flac"), "lrc-differs-from-published in song--")

    def test_renamed_song_with_review_edits_is_refused(self) -> None:
        old = self.root / "album" / "song.flac"
        self._review_save(self._align(old), self._report(old))
        renamed = self._rename(old, "01 other name.flac")
        self._refused(renamed, "saved-in-review-page")

    def _rename(self, old: Path, name: str) -> Path:
        renamed = old.with_name(name)
        old.rename(renamed)
        old.with_suffix(".lrc").rename(renamed.with_suffix(".lrc"))
        return renamed

    def test_renamed_song_edited_outside_the_page_is_refused(self) -> None:
        for number, saved_in_page in enumerate((False, True)):
            old = self.root / f"album{number}" / f"song{number}.flac"
            output = self._align(old, lyrics=self.LYRICS.replace("line", f"text{number}"))
            if saved_in_page:
                self._review_save(output, self._report(old))
            renamed = self._rename(old, f"0{number} other.flac")
            lrc = renamed.with_suffix(".lrc")
            lrc.write_bytes(lrc.read_bytes().replace(b"00:05", b"00:06"))
            self._refused(renamed, f"in song{number}--")

    def test_start_lead_hash_over_page_edits_is_not_proof_of_machine_output(self) -> None:
        old = self.root / "old" / "song.flac"
        output, report = self._align(old), self._report(old)
        self._review_save(output, report)
        output.write_bytes(output.read_bytes().replace(b"00:05.00", b"00:04.90"))   # apply_start_lead.py: other lines move, new hash
        payload = json.loads(report.read_text(encoding="utf-8"))
        payload["published_lrc_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        report.write_text(json.dumps(payload), encoding="utf-8")
        self._move("old", "new")
        self._refused(self.root / "new" / "song.flac", "review-edits-present in song--")

    def test_start_lead_hash_over_outside_edits_still_keeps_a_copy(self) -> None:
        song = self.root / "album" / "song.flac"
        output, report = self._align(song), self._report(song)
        edited = output.read_bytes().replace(b"00:03", b"00:04")
        output.write_bytes(edited)
        payload = json.loads(report.read_text(encoding="utf-8"))
        payload.update(published_lrc_sha256=hashlib.sha256(edited).hexdigest(), start_lead_retrofit=True)   # apply_start_lead.apply_song
        report.write_text(json.dumps(payload), encoding="utf-8")
        self._align(song, "--overwrite")
        self.assertEqual(len(self._copies(edited)), 1)
        self._align(song, "--overwrite")   # the fresh report is proof again
        self.assertEqual(len(list(self.reports.glob("*.discarded-*.lrc"))), 1)

    def test_renamed_song_with_joined_lines_is_refused(self) -> None:
        old = self.root / "album" / "song.flac"
        self._align(old, lyrics="[00:01.00]遠い空の向こう\n[00:03.00]君の声がする\n[00:05.00]もう一度だけ 会いたくて\n")
        renamed = self._rename(old, "01 other.flac")
        renamed.with_suffix(".lrc").write_bytes("[00:01.20]遠い空の向こう 君の声がする\n[00:05.10]もう一度だけ\n[00:06.00]会いたくて\n".encode())
        self._refused(renamed, "in song--")

    def test_one_common_line_of_a_vanished_song_is_no_evidence(self) -> None:
        gone = self.root / "gone" / "other.flac"
        self._align(gone, lyrics="[00:01.00]La la la la\n")
        shutil.rmtree(gone.parent)
        song = self.root / "album" / "song.flac"
        song.parent.mkdir()
        mine = b"[00:01.00]mine is this\n[00:02.00]La la la la\n"
        song.with_suffix(".lrc").write_bytes(mine)
        self._align(song, "--overwrite")
        self.assertEqual(len(self._copies(mine)), 1)

    def test_report_archived_under_a_dup_name_still_counts(self) -> None:
        old = self.root / "old" / "song.flac"
        self._review_save(self._align(old), self._report(old))
        self._move("old", "new")
        lrc = self.root / "new" / "song.lrc"
        lrc.write_bytes(lrc.read_bytes().replace(b"00:05", b"00:06"))
        archive = self.reports / "_archive" / "stale"
        archive.mkdir(parents=True)
        (archive / self._report(old).name).write_text("{}", encoding="utf-8")   # the name is taken
        archive_stale_reports.archive_report(self._report(old), archive)
        self._refused(lrc.with_suffix(".flac"), r"review-edits-present in song--.*\.dup2\.json")

    def test_lrc_changed_while_the_alignment_runs_is_kept(self) -> None:
        song = self.root / "album" / "song.flac"
        output = self._align(song)
        report = self._report(song).read_bytes()
        for before in (output.read_bytes(), None):   # replaced, and created where there was none
            if before is None:
                output.unlink()
            edited = b"[00:01.50]saved during the run\n"
            with mock.patch.object(auto_lrc, "find_anchor_hints", side_effect=lambda *_: output.write_bytes(edited) and None):
                with self.assertRaisesRegex(auto_lrc.LrcError, "changed while the alignment ran"):
                    self._align(song, "--overwrite")
            self.assertEqual(output.read_bytes(), edited)
            self.assertEqual(self._report(song).read_bytes(), report)

    def test_malformed_log_of_another_song_does_not_stop_the_run(self) -> None:
        self.reports.mkdir()
        (self.reports / "other--0123456789.review-edits.json").write_text(
            json.dumps({"last_lrc_sha256": [], "edits": [{"lrc_sha256_after": ["x"]}, 3]}), encoding="utf-8")
        song = self.root / "album" / "song.flac"
        song.parent.mkdir()
        song.with_suffix(".lrc").write_bytes(b"[00:01.00]mine\n")
        self._align(song, "--overwrite")
        self.assertEqual(len(self._copies(b"[00:01.00]mine\n")), 1)

    def test_discard_through_the_sibling_audio_frees_the_first_one_too(self) -> None:
        flac = self.root / "album" / "song.flac"
        edited = self._review_save(self._align(flac), self._report(flac))
        # The .m4a gets its own times, so the .flac report's hash no longer matches either.
        self._align(flac.with_suffix(".m4a"), "--overwrite", "--discard-manual-edits", lyrics=self.LYRICS.replace("00:01", "00:02"))
        self._align(flac, "--overwrite")
        self.assertEqual(len(self._copies(edited)), 1)
        self.assertEqual(len(list(self.reports.glob("*.discarded-*.review-edits.json"))), 1)

    def test_older_sibling_run_does_not_lift_the_refusal(self) -> None:
        flac = self.root / "album" / "song.flac"
        first = self._align(flac.with_suffix(".m4a")).read_bytes()
        output = self._align(flac, "--overwrite", lyrics=self.LYRICS.replace("00:01", "00:02"))
        self.assertNotEqual(output.read_bytes(), first)
        output.write_bytes(first)   # the owner put the first run's LRC back
        self._refused(flac, "lrc-differs-from-published")

    def test_sibling_run_that_repeats_a_saved_edit_does_not_lift_the_refusal(self) -> None:
        flac = self.root / "album" / "song.flac"
        output = self._align(flac)
        edited = output.read_bytes().replace(b"00:01", b"00:02")
        digest = hashlib.sha256(edited).hexdigest()
        (self.reports / "elsewhere--0123456789.review-edits.json").write_text(
            json.dumps({"edits": [{"lrc_sha256_after": digest}], "last_lrc_sha256": digest}), encoding="utf-8")
        output.unlink()
        self._align(flac.with_suffix(".m4a"), lyrics=self.LYRICS.replace("00:01", "00:02"))
        self.assertEqual(output.read_bytes(), edited)
        self._refused(flac, "lrc-differs-from-published")

    def test_start_lead_on_unedited_output_is_no_edit_although_an_older_report_differs(self) -> None:
        old = self.root / "old" / "song.flac"
        self._align(old)
        self._move("old", "new")
        song = self.root / "new" / "song.flac"
        output = self._align(song, "--overwrite")
        led = output.read_bytes().replace(b"00:0", b"00:1")
        output.write_bytes(led)
        payload = json.loads(self._report(song).read_text(encoding="utf-8"))
        payload.update(published_lrc_sha256=hashlib.sha256(led).hexdigest(), start_lead_retrofit=True)   # apply_start_lead.apply_song
        self._report(song).write_text(json.dumps(payload), encoding="utf-8")
        self._align(song, "--overwrite")
        self.assertEqual(len(self._copies(led)), 1)

    def test_reports_archived_as_stale_still_count(self) -> None:
        old = self.root / "old" / "song.flac"
        self._review_save(self._align(old), self._report(old))
        self._move("old", "new")
        archive = self.reports / "_archive" / "stale_2026-12-23"
        archive.mkdir(parents=True)
        for path in [path for path in self.reports.iterdir() if path.is_file()]:
            shutil.move(str(path), str(archive / path.name))
        self._refused(self.root / "new" / "song.flac", "saved-in-review-page")

    def test_sibling_m4a_is_refused(self) -> None:
        flac = self.root / "album" / "song.flac"
        self._review_save(self._align(flac), self._report(flac))
        lrc = flac.with_suffix(".lrc")
        lrc.write_bytes(lrc.read_bytes().replace(b"00:05", b"00:06"))   # later zh or timing change made outside the page
        self._refused(flac.with_suffix(".m4a"), "review-edits-present in song--")

    def test_another_report_folder_is_refused_through_the_default_one(self) -> None:
        song = self.root / "album" / "song.flac"
        default = self.root / "default-reports"
        self._review_save(self._align(song, reports=default), self._report(song, default))
        self._refused(song, "saved-in-review-page")

    def test_unedited_machine_output_is_overwritten_without_a_copy(self) -> None:
        old = self.root / "old" / "song.flac"
        self._align(old)
        self._move("old", "new")
        self._align(self.root / "new" / "song.flac", "--overwrite")
        self._align(self.root / "new" / "song.m4a", "--overwrite")
        self._align(self._rename(self.root / "new" / "song.m4a", "renamed.m4a"), "--overwrite")
        self.assertEqual(list(self.reports.glob("*.discarded-*")), [])

    def test_same_name_in_another_album_is_not_refused(self) -> None:
        first = self.root / "A" / "01.flac"
        self._review_save(self._align(first), self._report(first))
        second = self.root / "B" / "01.flac"
        second.parent.mkdir()
        foreign = "[00:02.00]else one\n[00:07.00]else two\n".encode()
        second.with_suffix(".lrc").write_bytes(foreign)
        self._align(second, "--overwrite", lyrics="[00:02.00]else one\n[00:07.00]else two\n")
        self.assertEqual(len(self._copies(foreign)), 1)   # unknown origin: replaced, but a copy is kept
        # Also when the other album has been moved away since.
        self._move("A", "elsewhere")
        third = self.root / "C" / "01.flac"
        third.parent.mkdir()
        third.with_suffix(".lrc").write_bytes(foreign + b"[00:08.00]more\n")
        self._align(third, "--overwrite")
        self.assertEqual(len(self._copies(foreign + b"[00:08.00]more\n")), 1)

    def test_r2_refuses_a_moved_song_before_any_stage(self) -> None:
        old = self.root / "old" / "song.flac"
        self._review_save(self._align(old), self._report(old))
        self._move("old", "new")
        audio = self.root / "new" / "song.flac"
        error = io.StringIO()
        with mock.patch.object(r2_pipeline, "_run_backend", side_effect=AssertionError("backend called")), redirect_stderr(error):
            result = r2_pipeline.main(["--work-dir", str(self.root / "work"), "--", str(audio), "--report-dir", str(self.reports),
                                       "--overwrite", "--timing-source", "lyrics"])
        self.assertEqual(result, 2)
        self.assertIn("saved-in-review-page", error.getvalue())


if __name__ == "__main__":
    unittest.main()
