"""Review server memory behaviour: slim discovery cache, payload reuse across full rebuilds, MemoryError handling (REVIEWOOM)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import review_server  # noqa: E402

HEADER = "# DF 審核 checklist\n\n| # | 完成 | 狀態 | 歌曲 | 專輯資料夾 | 備註 |\n|---|---|---|---|---|---|\n"
LONG_AGO = 3600  # seconds: older than the stamp settle window


def age(path, seconds=LONG_AGO):
    info = pathlib.Path(path).stat()
    stamp = info.st_mtime_ns - seconds * 1_000_000_000
    os.utime(path, ns=(stamp, stamp))


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"LRC_EXPORT_ARCHIVE_DIR": "off"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.music = self.root / "Music" / "Album"
        self.music.mkdir(parents=True)
        self.reports = self.root / "outputs" / "reports"
        self.reports.mkdir(parents=True)
        self.bench = self.root / "bench"
        self.bench.mkdir()

    def song(self, name, *, output=None, write_lrc=True, audio_exists=True, folder=None, extra=None, report_dir=None):
        folder = folder or self.music
        audio = folder / f"{name}.flac"
        if audio_exists:
            audio.write_bytes(b"0123456789")
        lrc = output or folder / f"{name}.lrc"
        if write_lrc and output is None:
            lrc.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        assignments = [{"entry": n, "lrc_tag": f"[00:0{n}.00]", "review_required": True, "verification_status": "review-required",
                        "candidates": [{"time": n + 0.4, "source": "ctc", "score": .9}]} for n in (1, 2)]
        data = {"audio_path": str(audio), "ctc_audio_path": "", "output_path": str(lrc), "display_lines": 2, "timing_entries": 2,
                "duration_seconds": 10.0, "assignments": assignments}
        data.update(extra or {})
        report = (report_dir or self.reports) / f"{name}.align-report.json"
        report.write_text(json.dumps(data), encoding="utf-8")
        return report, audio, lrc

    def age_everything(self):
        for item in sorted(self.root.rglob("*"), key=lambda path: len(path.parts), reverse=True):  # files, then the folders holding them
            age(item)

    def log(self):
        path = self.reports.parent / "review-server.log"
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


class DiscoveryParity(Fixture):
    """The slim index must find exactly what the old full-parse path found."""

    def full_parse(self):
        # the old behaviour: discovery works on the whole parsed report
        return mock.patch.object(review_server, "_slim_of", lambda data: data)

    def discover(self, targets, **kwargs):
        anchors = {}
        found, excluded = review_server._report_files(targets, self.reports, anchors=anchors, **kwargs)
        return [str(item) for item in found], [str(item) for item in excluded], {str(k): str(v) for k, v in anchors.items()}

    def build_world(self):
        self.song("plain")
        self.song("plain2")
        # a foreign-output (benchmark) report whose song also has its own report
        _r, _a, _l = self.song("dup")
        foreign = self.bench / "dup_benchmark.lrc"
        foreign.write_bytes(b"[00:01.00]one\n")
        self.song("dup--bench", output=foreign, extra={"audio_path": str(self.music / "dup.flac")})
        # a lone benchmark report (no owner): the sidecar / lrc_missing path
        lone = self.bench / "lone_benchmark.lrc"
        lone.write_bytes(b"[00:01.00]one\n")
        self.song("lone", output=lone)
        # a song moved after alignment: its audio now lives elsewhere, found by name
        moved_dir = self.root / "Moved"
        moved_dir.mkdir()
        self.song("wandered", audio_exists=False, write_lrc=False)
        (moved_dir / "wandered.flac").write_bytes(b"0123456789")
        (moved_dir / "wandered.lrc").write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        # excluded: an _archive report, an "LRC bk" output, a corrupt report, a report without audio_path, a non-object report
        archive = self.reports / "_archive"
        archive.mkdir()
        self.song("archived", report_dir=archive)
        backup = self.music / "LRC bk"
        backup.mkdir()
        (backup / "bk.lrc").write_bytes(b"[00:01.00]x\n")
        self.song("bk", output=backup / "bk.lrc")
        (self.reports / "corrupt.align-report.json").write_text("{not json", encoding="utf-8")
        (self.reports / "noaudio.align-report.json").write_text(json.dumps({"output_path": "x.lrc"}), encoding="utf-8")
        (self.reports / "list.align-report.json").write_text("[1, 2]", encoding="utf-8")
        # an already relocated report (save / convert rebuilds)
        self.song("rel", extra={"review_relocated_from": {"audio_path": str(self.root / "gone" / "rel.flac")}})
        return moved_dir

    def test_report_dir_scan_matches_the_full_parse_path(self) -> None:
        self.build_world()
        new = self.discover([])
        with self.full_parse():
            old = self.discover([])
        self.assertEqual(new, old)
        names = [pathlib.Path(item).name for item in new[0]]
        self.assertIn("plain.align-report.json", names)
        self.assertNotIn("dup--bench.align-report.json", names, "a benchmark report of a song with its own report is not listed")
        self.assertNotIn("archived.align-report.json", names)
        excluded = {pathlib.Path(item).name for item in new[1]}
        self.assertTrue({"corrupt.align-report.json", "noaudio.align-report.json", "list.align-report.json", "bk.align-report.json"} <= excluded, excluded)

    def test_file_and_folder_targets_match_the_full_parse_path(self) -> None:
        moved = self.build_world()
        targets = [
            [moved / "wandered.flac"],  # a moved song, matched by name through the opened file
            [moved],  # ... through the opened folder
            [self.music / "plain.flac"],
            [self.music / "dup.flac"],
            [self.bench / "lone_benchmark.lrc"],
            [self.reports / "plain.align-report.json"],
            [self.music],
        ]
        for target in targets:
            with self.subTest(target=[str(item) for item in target]):
                new = self.discover(target)
                with self.full_parse():
                    old = self.discover(target)
                self.assertEqual(new, old)
        self.assertEqual(len(self.discover([moved / "wandered.flac"])[0]), 1)

    def test_store_lists_the_same_songs_and_hides_the_same_checklist_songs(self) -> None:
        self.build_world()
        checklist = self.root / "DF_checklist.md"
        rows = HEADER + "| 1 | ☐ | ☐ 未審 | plain | Album | |\n| 2 | ☑ | ☑ PASS | plain2 | Album | |\n"
        checklist.write_bytes(("﻿" + rows).replace("\n", "\r\n").encode("utf-8"))
        new = review_server.ReviewStore(self.reports, [], checklist=checklist)
        with self.full_parse():
            old = review_server.ReviewStore(self.reports, [], checklist=checklist)

        def digest(store):
            return json.dumps([store.songs, store.hidden_songs, [str(item) for item in store.excluded], store.checklist_notice],
                              default=str, sort_keys=True)

        self.assertEqual(digest(new), digest(old))
        self.assertTrue(new.hidden_songs, "the fixture hides a song")
        self.assertIn("plain", [song["song"] for song in new.songs])

    def test_a_slim_view_keeps_only_discovery_fields(self) -> None:
        report, _a, _l = self.song("big", extra={"huge": ["x" * 100] * 1000})
        parsed = {}
        review_server._report_files([], self.reports, cache=parsed)
        view = parsed[report]
        self.assertEqual(set(view), {"audio_path", "output_path"})
        self.assertNotIn("assignments", view)


class RebuildReuse(Fixture):
    def make_store(self, count=4):
        for index in range(count):
            self.own_folder(f"s{index}")
        self.age_everything()
        return review_server.ReviewStore(self.reports, [], scan_report_dir=True)

    def own_folder(self, name):
        """A song in a folder of its own, as in a real library: a file added for one song moves no other song's folder."""
        folder = self.root / "Lib" / name
        folder.mkdir(parents=True)
        return self.song(name, folder=folder)

    def counted(self):
        calls = {"load": [], "payload": []}
        real_load, real_payload = review_server._load_report, review_server._song_payload

        def load(path):
            calls["load"].append(pathlib.Path(path).name)
            return real_load(path)

        def payload(path, *args, **kwargs):
            calls["payload"].append(pathlib.Path(path).name)
            return real_payload(path, *args, **kwargs)

        return calls, mock.patch.object(review_server, "_load_report", load), mock.patch.object(review_server, "_song_payload", payload)

    def test_unchanged_reports_are_not_parsed_again_on_a_full_rebuild(self) -> None:
        store = self.make_store()
        first = [dict(song) for song in store.songs]
        self.assertEqual(len(store._stamps), 4, "every settled song is stamped")
        calls, load, payload = self.counted()
        with load, payload, mock.patch.object(review_server.json, "loads", wraps=review_server.json.loads) as decodes:
            store.reload()
            self.assertEqual((calls["load"], calls["payload"], decodes.call_count), ([], [], 0))
        self.assertEqual(json.dumps(store.songs, default=str, sort_keys=True), json.dumps(first, default=str, sort_keys=True))

    def test_a_changed_report_and_a_new_report_are_read_the_rest_are_not(self) -> None:
        store = self.make_store()
        changed = self.reports / "s1.align-report.json"
        data = json.loads(changed.read_text(encoding="utf-8"))
        data["duration_seconds"] = 99.0
        changed.write_text(json.dumps(data), encoding="utf-8")
        self.own_folder("fresh")
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(sorted(calls["load"]), ["fresh.align-report.json", "s1.align-report.json"])
        self.assertEqual(sorted(calls["payload"]), ["fresh.align-report.json", "s1.align-report.json"])
        self.assertEqual({song["song"]: song["song_risk"] for song in store.songs if song["song"] == "s1"}, {"s1": store.songs[1]["song_risk"]})
        self.assertEqual(next(song for song in store.songs if song["song"] == "s1")["report_data"]["duration_seconds"], 99.0)

    def test_a_changed_lrc_sidecar_or_folder_makes_that_song_read_again(self) -> None:
        store = self.make_store()
        lrc = self.root / "Lib" / "s2" / "s2.lrc"
        lrc.write_bytes(b"[00:01.00]one\n[00:02.00]TWO\n")  # new mtime: this song's payload is stale
        (self.root / "Lib" / "s3" / "s3.review-edits.json").write_text("{}", encoding="utf-8")
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(sorted(calls["payload"]), ["s2.align-report.json", "s3.align-report.json"])
        self.assertEqual(calls["load"], [], "discovery still has the slim views")

    def test_a_file_appearing_in_a_songs_folder_makes_its_songs_read_again(self) -> None:
        store = self.make_store(2)
        other = self.root / "Other"
        other.mkdir()
        self.song("elsewhere", folder=other)
        self.age_everything()
        store.reload()
        (other / "elsewhere.wav").write_bytes(b"x")  # folder mtime moves: a relocation / embedded-lyrics lookup could now land differently
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(calls["payload"], ["elsewhere.align-report.json"])

    def test_freshly_written_inputs_are_never_reused(self) -> None:
        for index in range(2):
            self.song(f"s{index}")  # not aged: their mtimes are inside the settle window
        store = review_server.ReviewStore(self.reports, [], scan_report_dir=True)
        self.assertEqual(store._stamps, {})
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(sorted(calls["payload"]), ["s0.align-report.json", "s1.align-report.json"])

    def test_the_slim_cache_follows_size_and_mtime(self) -> None:
        store = self.make_store(2)
        target = self.reports / "s0.align-report.json"
        data = json.loads(target.read_text(encoding="utf-8"))
        data["audio_path"] = str(self.music / "s0.flac")  # same audio, longer text: size moves
        data["note"] = "x" * 50
        target.write_text(json.dumps(data), encoding="utf-8")
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(calls["load"], ["s0.align-report.json"])

    def test_a_reused_payload_is_the_same_object_and_is_not_mutated_by_a_rebuild(self) -> None:
        store = self.make_store()
        before_objects = list(store.songs)
        before = [copy.deepcopy(song["rows"]) for song in store.songs]
        served = [json.dumps(review_server._public_song(song), default=str, sort_keys=True) for song in store.songs]
        applied = []
        real = review_server._apply_romaji
        with mock.patch.object(review_server, "_apply_romaji", lambda song: (applied.append(song["song"]), real(song))[1]):
            store.reload()
        self.assertEqual(applied, [], "a reused payload is shared with the live list: nothing touches it off-lock")
        self.assertTrue(all(new is old for new, old in zip(store.songs, before_objects)))
        self.assertEqual([song["rows"] for song in store.songs], before)
        self.assertEqual([json.dumps(review_server._public_song(song), default=str, sort_keys=True) for song in store.songs], served,
                         "the romaji a client gets is unchanged: _public_song applies it at every serve")

    def test_an_original_path_that_reappears_makes_a_relocated_song_read_again(self) -> None:
        for name in ("s0", "s1"):
            self.own_folder(name)
        away = self.root / "Away"
        away.mkdir()
        report, audio, lrc = self.song("moved", folder=self.root / "Lib" / "s1", output=away / "moved.lrc")
        (audio.parent / "moved.lrc").write_bytes(b"[00:01.00]one\n[00:02.00]two\n")  # the LRC beside the audio: the report's own path (Away) is missing
        self.age_everything()
        store = review_server.ReviewStore(self.reports, [], scan_report_dir=True)
        moved = next(song for song in store.songs if song["song"] == "moved")
        self.assertEqual(moved["output_path"], str(audio.parent / "moved.lrc"))
        self.assertEqual(moved["report_data"]["review_relocated_from"], {"output_path": str(away / "moved.lrc")})
        self.assertIn(str(report), store._stamps)
        (away / "moved.lrc").write_bytes(b"[00:01.00]one\n[00:02.00]ORIGINAL\n")  # the user restores the original LRC
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(calls["payload"], ["moved.align-report.json"])

    def test_a_harmony_stem_that_appears_after_its_sidecar_makes_the_song_read_again(self) -> None:
        for index in range(2):
            self.own_folder(f"s{index}")
        stems = self.root / "Stems"
        stems.mkdir()
        stem = stems / "s1.harm.flac"
        lrc = self.root / "Lib" / "s1" / "s1.lrc"
        sidecar = self.root / "Lib" / "s1" / ("s1" + review_server.harmony_candidates.SUFFIX)
        sidecar.write_text(json.dumps({"schema": review_server.harmony_candidates.SCHEMA, "lrc_sha256": hashlib.sha256(lrc.read_bytes()).hexdigest(),
                                       "lines_total": 2, "harmony_audio": str(stem), "lines": [{"entry": 1, "start_cs": 100}]}), encoding="utf-8")
        self.age_everything()
        store = review_server.ReviewStore(self.reports, [], scan_report_dir=True)
        self.assertFalse(store.songs[1]["has_harmony"], "the stem is not there yet")
        self.assertIn(str(stem), [item for item, _ in review_server._payload_stamp(store.songs[1])[0]], "its path is stamped although it is absent")
        stem.write_bytes(b"0123456789")
        calls, load, payload = self.counted()
        with load, payload:
            store.reload()
        self.assertEqual(calls["payload"], ["s1.align-report.json"])
        self.assertTrue(store.songs[1]["has_harmony"])
        self.assertEqual(store.songs[1]["harmony_audio_path"], str(stem))

    def test_a_report_that_turns_corrupt_is_excluded_not_reused(self) -> None:
        store = self.make_store(2)
        (self.reports / "s0.align-report.json").write_text("{broken", encoding="utf-8")
        age(self.reports / "s0.align-report.json")
        store.reload()
        self.assertEqual([song["song"] for song in store.songs], ["s1"])
        self.assertEqual([item.name for item in store.excluded], ["s0.align-report.json"])


class MemoryErrors(Fixture):
    def setUp(self) -> None:
        super().setUp()
        for index in range(3):
            self.song(f"s{index}")
        self.age_everything()
        self.store = review_server.ReviewStore(self.reports, [], scan_report_dir=True)
        self.store._rebuild_pending = False

    def other_folder(self):
        folder = self.root / "Elsewhere"
        folder.mkdir(exist_ok=True)
        return folder

    def add_song(self, name="fresh"):
        report, *_ = self.song(name)
        return report

    def failing_read(self, bad_name, failures=None):
        real = pathlib.Path.read_text
        counter = {"n": 0}

        def read_text(path, *args, **kwargs):
            if path.name == bad_name and path.suffix == ".json" and (failures is None or counter["n"] < failures):
                counter["n"] += 1
                raise MemoryError()
            return real(path, *args, **kwargs)

        return mock.patch.object(pathlib.Path, "read_text", read_text), counter

    def test_memory_error_keeps_the_previous_list_logs_one_line_and_recovers(self) -> None:
        before = list(self.store.songs)
        generation = self.store.generation
        self.add_song()
        patch, counter = self.failing_read("fresh.align-report.json")
        with patch, mock.patch.object(sys, "stderr") as stderr:
            result = self.store.refresh_if_changed()  # no exception escapes
            self.assertEqual(result, generation)
            self.assertEqual(self.store.songs, before, "the previous list is kept, not half adopted")
            self.assertEqual(self.store.generation, generation)
            self.assertEqual(counter["n"], 2, "retried once after gc.collect(), then given up")
            lines = [line for line in self.log() if "rebuild abandoned" in line]
            self.assertEqual(len(lines), 1, self.log())
            self.assertIn("MemoryError", lines[0])
            self.assertIn("keeping the previous list (3 songs)", lines[0])
            self.assertTrue(stderr.write.called)
            # back-off: the next polls do not read anything again (no tight retry loop, no repeated full rebuild)
            for _ in range(3):
                self.store.refresh_if_changed()
            self.assertEqual(counter["n"], 2)
            self.assertEqual(len([line for line in self.log() if "rebuild abandoned" in line]), 1)
        # memory is back and the back-off is over: the next poll adopts the new list
        self.store._retry_at = 0.0
        self.store.refresh_if_changed()
        self.assertEqual(sorted(song["song"] for song in self.store.songs), ["fresh", "s0", "s1", "s2"])
        self.assertFalse(self.store._rebuild_pending)
        self.assertGreater(self.store.generation, generation)

    def test_a_single_failed_attempt_is_retried_and_the_rebuild_goes_through(self) -> None:
        self.add_song()
        patch, counter = self.failing_read("fresh.align-report.json", failures=1)
        with patch:
            self.store.refresh_if_changed()
        self.assertEqual(counter["n"], 1)
        self.assertEqual(len(self.store.songs), 4)
        self.assertEqual([line for line in self.log() if "rebuild abandoned" in line], [])

    def test_backoff_doubles_and_is_capped(self) -> None:
        self.add_song()
        patch, _counter = self.failing_read("fresh.align-report.json")
        with patch, mock.patch.object(review_server, "REBUILD_BACKOFF_S", 10.0), mock.patch.object(review_server, "REBUILD_BACKOFF_MAX_S", 25.0):
            gaps = []
            for _ in range(3):
                self.store._retry_at = 0.0
                self.store.refresh_if_changed()
                gaps.append(round(self.store._retry_at - review_server.time.monotonic()))
        self.assertEqual(gaps, [10, 20, 25])

    def test_memory_error_in_the_parse_of_a_listed_song_abandons_instead_of_dropping_it(self) -> None:
        self.add_song()
        before = list(self.store.songs)
        real = review_server._song_payload

        def payload(path, *args, **kwargs):
            if pathlib.Path(path).name == "s1.align-report.json":
                raise MemoryError()
            return real(path, *args, **kwargs)

        # s1 must be re-read for the payload to be built again
        (self.reports / "s1.align-report.json").write_text((self.reports / "s1.align-report.json").read_text(encoding="utf-8"), encoding="utf-8")
        with mock.patch.object(review_server, "_song_payload", payload):
            self.store.refresh_if_changed()
        self.assertEqual(self.store.songs, before)
        self.assertEqual(len(self.store.songs), 3)
        self.assertTrue(self.store._rebuild_pending)
        self.assertFalse(any("load_error" in song for song in self.store.songs), "never a stub for an out-of-memory report")

    def test_import_after_an_abandoned_rebuild_does_not_report_the_song_as_imported(self) -> None:
        report, audio, _lrc = self.song("fresh")
        before = (self.store.generation, list(self.store.changes), self.store.version, dict(self.store.file_stats), list(self.store.songs))
        patch, _counter = self.failing_read("fresh.align-report.json")
        with patch, mock.patch.object(sys, "stderr"):
            self.assertFalse(self.store.reload(), "reload says the rebuild was abandoned")
            self.store.add_target(str(audio))
        self.assertEqual((self.store.generation, list(self.store.changes), self.store.version, dict(self.store.file_stats), list(self.store.songs)), before,
                         "no bump, no new baseline: the song is not listed yet")
        self.assertTrue(self.store._rebuild_pending)
        self.assertIn(review_server.review_checklist.audio_key(str(audio)), self.store._pinned, "the pin stays: the retry lists it")
        self.store._retry_at = 0.0
        self.store.refresh_if_changed()
        self.assertIn("fresh", [song["song"] for song in self.store.songs])

    def test_import_with_an_adopted_rebuild_bumps_as_before(self) -> None:
        # behaviour guard of the success path: an owed rebuild is paid by the import, the song is listed, the new baseline covers it
        _report, audio, _lrc = self.song("fresh")
        self.store._rebuild_pending = True
        self.store._retry_at = review_server.time.monotonic() + 1000
        generation = self.store.generation
        self.assertNotIn("fresh", [song["song"] for song in self.store.songs])
        self.store.add_target(str(audio))
        self.assertEqual(self.store.generation, generation + 1)
        self.assertEqual(self.store.changes[-1][1], "full")
        self.assertIn("fresh", [song["song"] for song in self.store.songs])
        self.assertFalse(self.store._rebuild_pending, "the import's own build paid the owed rebuild")
        with mock.patch.object(self.store, "_build", side_effect=AssertionError("nothing is left to rebuild")):
            self.assertEqual(self.store.refresh_if_changed(), generation + 1, "the baseline already covers the imported song")

    def poll_with_import_in_the_middle(self, *, import_fails):
        """An older poll build finishes its scan, THEN a song is imported (its report is written meanwhile), THEN the poll adopts its result."""
        self.song("other")  # a new report: the poll has something to rebuild
        real_build = self.store._build
        built, proceed = threading.Event(), threading.Event()
        poller = {}

        def build():
            result = real_build()
            if threading.get_ident() == poller.get("id"):
                built.set()
                self.assertTrue(proceed.wait(30))
            return result

        def poll():
            poller["id"] = threading.get_ident()
            self.store.refresh_if_changed()

        with mock.patch.object(self.store, "_build", build):
            thread = threading.Thread(target=poll)
            thread.start()
            try:
                self.assertTrue(built.wait(30))
                _report, audio, _lrc = self.song("fresh")
                if import_fails:
                    patch, _counter = self.failing_read("fresh.align-report.json")
                    with patch, mock.patch.object(sys, "stderr"):
                        self.store.add_target(str(audio))
                else:
                    self.store.add_target(str(audio))
            finally:
                proceed.set()
                thread.join(30)
        self.assertFalse(thread.is_alive())

    def test_a_failed_import_is_not_lost_to_an_older_poll_build(self) -> None:
        generation = self.store.generation
        self.poll_with_import_in_the_middle(import_fails=True)
        self.assertEqual(self.store.generation, generation, "the older build was dropped, the abandoned import moved nothing")
        self.assertTrue(self.store._rebuild_pending, "the owed rebuild was not cleared by the older build")
        self.store._retry_at = 0.0
        self.store.refresh_if_changed()
        names = [song["song"] for song in self.store.songs]
        self.assertIn("fresh", names)
        self.assertIn("other", names)
        self.assertFalse(self.store._rebuild_pending)

    def test_a_successful_import_is_not_lost_to_an_older_poll_build(self) -> None:
        self.poll_with_import_in_the_middle(import_fails=False)
        self.assertIn("fresh", [song["song"] for song in self.store.songs])
        self.store.refresh_if_changed()
        names = [song["song"] for song in self.store.songs]
        self.assertIn("fresh", names)
        self.assertIn("other", names)

    def test_while_backing_off_a_change_owned_by_single_songs_still_refreshes_those_songs(self) -> None:
        self.store._rebuild_pending = True
        self.store._retry_at = review_server.time.monotonic() + 1000
        generation = self.store.generation
        lrc = self.root / "Music" / "Album" / "s1.lrc"
        lrc.write_bytes(b"[00:01.00]one\n[00:02.00]CHANGED\n")
        with mock.patch.object(self.store, "_build", side_effect=AssertionError("no full rebuild while backing off")):
            self.assertGreater(self.store.refresh_if_changed(), generation)
        self.assertEqual(self.store.changes[-1][:2], (self.store.generation, "song"))
        self.assertEqual(self.store.changes[-1][2], (1,))
        self.assertTrue(self.store._rebuild_pending, "the full rebuild is still owed")
        generation = self.store.generation
        self.song("fresh", folder=self.other_folder())  # a new report (in a folder no listed song uses): that one waits for the back-off
        with mock.patch.object(self.store, "_build", side_effect=AssertionError("no full rebuild while backing off")):
            self.assertEqual(self.store.refresh_if_changed(), generation)
            self.assertEqual(self.store.refresh_if_changed(), generation)
        self.store._retry_at = 0.0
        self.store.refresh_if_changed()
        self.assertIn("fresh", [song["song"] for song in self.store.songs])
        self.assertFalse(self.store._rebuild_pending)

    def test_while_backing_off_a_mixed_change_refreshes_the_owned_part_and_keeps_the_rest_owed(self) -> None:
        self.store._rebuild_pending = True
        self.store._retry_at = review_server.time.monotonic() + 1000
        generation = self.store.generation
        old_payload = self.store.songs[1]
        report, _audio, _lrc = self.song("fresh", folder=self.other_folder())  # a new report: needs the full rebuild
        (self.root / "Music" / "Album" / "s1.lrc").write_bytes(b"[00:01.00]one\n[00:02.00]CHANGED\n")  # and an edited LRC of a listed song
        with mock.patch.object(self.store, "_build", side_effect=AssertionError("no full rebuild while backing off")):
            self.assertGreater(self.store.refresh_if_changed(), generation)
            self.assertEqual(self.store.changes[-1][:2], (self.store.generation, "song"))
            self.assertEqual(self.store.changes[-1][2], (1,))
            self.assertIsNot(self.store.songs[1], old_payload, "the owned song was re-read")
            self.assertNotIn(str(report), self.store.file_stats, "the unowned report is still not baselined")
            self.assertTrue(self.store._rebuild_pending)
            generation = self.store.generation
            self.assertEqual(self.store.refresh_if_changed(), generation, "nothing owned is left: the poll waits for the back-off")
        self.assertNotIn("fresh", [song["song"] for song in self.store.songs])
        self.store._retry_at = 0.0
        self.store.refresh_if_changed()
        self.assertIn("fresh", [song["song"] for song in self.store.songs])
        self.assertFalse(self.store._rebuild_pending)

    def test_while_backing_off_with_nothing_changed_nothing_happens(self) -> None:
        self.store._rebuild_pending = True
        self.store._retry_at = review_server.time.monotonic() + 1000
        generation = self.store.generation
        with mock.patch.object(self.store, "_build", side_effect=AssertionError("no full rebuild while backing off")):
            self.assertEqual(self.store.refresh_if_changed(), generation)

    def test_song_keeps_its_payload_when_memory_runs_out(self) -> None:
        current = self.store.song(0)
        patch, _counter = self.failing_read(pathlib.Path(current["report"]).name)
        with patch:
            again = self.store.song(0)
        self.assertNotIn("load_error", again)
        self.assertEqual(again["song"], current["song"])

    def test_a_song_that_ran_out_of_memory_keeps_its_baseline_and_is_read_again_without_another_disk_edit(self) -> None:
        old_payload = self.store.songs[1]
        generation = self.store.generation
        (self.root / "Music" / "Album" / "s1.lrc").write_bytes(b"[00:01.00]one\n[00:02.00]CHANGED\n")
        baseline = dict(self.store.file_stats)
        patch, counter = self.failing_read("s1.align-report.json")
        with patch:
            for _attempt in range(3):
                reads = counter["n"]
                self.assertEqual(self.store.refresh_if_changed(), generation, "nothing was refreshed, so nothing is announced")
                self.assertGreater(counter["n"], reads, "every poll reads the failed song again")
                self.assertIs(self.store.songs[1], old_payload)
                self.assertEqual(self.store.file_stats, baseline, "the failed song keeps its old baseline")
        self.assertGreater(self.store.refresh_if_changed(), generation, "memory is back: the next poll refreshes it, no further disk edit needed")
        self.assertEqual(self.store.changes[-1][:3], (self.store.generation, "song", (1,)))
        self.assertIsNot(self.store.songs[1], old_payload)
        self.assertEqual(self.store.refresh_if_changed(), self.store.generation, "and then it is settled")

    def test_reread_song_reports_an_out_of_memory_failure(self) -> None:
        current = self.store.song(0)
        patch, _counter = self.failing_read(pathlib.Path(current["report"]).name)
        with patch:
            payload, ok = self.store.reread_song(0)
        self.assertFalse(ok)
        self.assertIs(payload, current)
        self.assertTrue(self.store.reread_song(0)[1])

    def test_the_first_build_without_memory_serves_an_empty_list_and_retries(self) -> None:
        patch, _counter = self.failing_read("s0.align-report.json")
        with patch:
            store = review_server.ReviewStore(self.reports, [], scan_report_dir=True)
        self.assertEqual(store.songs, [])
        self.assertTrue(store._rebuild_pending)
        store._retry_at = 0.0
        store.refresh_if_changed()
        self.assertEqual(len(store.songs), 3)

    def test_fault_file_hook_is_inert_without_the_env_var_and_only_in_poll_rebuilds(self) -> None:
        fault = self.root / "fault.flag"
        fault.write_text("x")
        self.add_song()
        with mock.patch.dict(os.environ, {"LRC_REVIEW_FAULT_FILE": str(fault)}):
            review_server.ReviewStore(self.reports, [], scan_report_dir=True)  # the first build is never faulted
            self.store.refresh_if_changed()  # a poll rebuild is
            self.assertTrue(self.store._rebuild_pending)
            fault.unlink()
            self.store._retry_at = 0.0
            self.store.refresh_if_changed()
            self.assertFalse(self.store._rebuild_pending)
        self.assertEqual(len(self.store.songs), 4)
        fault.write_text("x")
        os.environ.pop("LRC_REVIEW_FAULT_FILE", None)
        self.song("another")
        self.store.refresh_if_changed()
        self.assertEqual(len(self.store.songs), 5, "no env var, no fault")


class SharedAudioSave(Fixture):
    """Two reports share one FLAC: a save of the first re-reads the second too (absorb_change)."""
    failing_read = MemoryErrors.failing_read

    def setUp(self) -> None:
        super().setUp()
        self.song("s0")
        _report, shared, self.lrc1 = self.song("s1")
        _report, _audio, self.lrc2 = self.song("s2", extra={"audio_path": str(shared)})
        self.age_everything()
        self.store = review_server.ReviewStore(self.reports, [], scan_report_dir=True)
        self.store._rebuild_pending = False

    def test_a_co_owner_that_ran_out_of_memory_on_a_save_is_read_again_by_the_next_poll(self) -> None:
        names = [song["song"] for song in self.store.songs]
        first, second = names.index("s1"), names.index("s2")
        self.assertIn(second, {i for key in self.store._own_files(first) for i in self.store._owners().get(key, ())}, "the two songs share the FLAC")
        old_payload = self.store.songs[second]
        self.lrc1.write_bytes(b"[00:01.00]one\n[00:02.00]SAVED\n")  # the save the page made
        self.lrc2.write_bytes(b"[00:01.00]one\n[00:02.00]CHANGED BY THE SAVE OR AN EDIT\n")  # the co-owner's own LRC moved too
        baseline = {key: self.store.file_stats.get(key) for key in self.store._own_files(second)}
        patch, _counter = self.failing_read("s2.align-report.json")
        with patch:
            self.store.absorb_change(first)
        self.assertIs(self.store.songs[second], old_payload, "the co-owner's re-read failed: its old payload stays")
        for key, value in baseline.items():
            if key != str(self.lrc1):
                self.assertEqual(self.store.file_stats.get(key), value, "a failed co-owner's files keep their old baseline: %s" % key)
        generation = self.store.generation
        self.assertGreater(self.store.refresh_if_changed(), generation, "memory is back: the next poll reads the co-owner, no further disk edit needed")
        self.assertIsNot(self.store.songs[second], old_payload)
        self.assertEqual(self.store.refresh_if_changed(), self.store.generation, "and then it is settled")


if __name__ == "__main__":
    unittest.main()
