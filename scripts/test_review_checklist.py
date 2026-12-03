from __future__ import annotations

import http.client
import subprocess
import re
import json
import os
import sys
import tempfile
import threading
import urllib.parse
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import review_checklist
import review_server

HEADER = "# DF 審核 checklist\n\n| # | 完成 | 狀態 | 歌曲 | 專輯資料夾 | 備註 |\n|---|---|---|---|---|---|\n"


def row(number, status, title, album, note=""):
    done = "☑" if status in ("PASS", "CHECKED") else "☐"
    return f"| {number} | {done} | {status} | {title} | {album} | {note} |\n"


class ParserTests(unittest.TestCase):
    def test_bom_marks_trailing_space_and_fullwidth(self) -> None:
        text = "\ufeff" + HEADER + row(1, "未審", "Mas？uerade ", "Album A ") + row(2, "PASS", "Song B", "Album B")
        parsed = review_checklist.parse(text)
        self.assertEqual(parsed["table_rows"], 2)
        self.assertEqual(parsed["parsed_rows"], 2)
        keys = {key: status for key, _title, status, _row in parsed["rows"]}
        self.assertEqual(keys[review_checklist.key_of("album a", "Mas?uerade")], "未審")
        self.assertEqual(keys[review_checklist.audio_key(r"D:\Music\Album A\Mas?uerade.flac")], "未審")
        self.assertEqual(review_checklist.audio_key(r"D:\Music\Album A\Mas？uerade.flac"), review_checklist.key_of("Album A", "Mas?uerade"))

    def test_pipe_in_title_and_in_note(self) -> None:
        text = HEADER + row(1, "未審", "A | B", "Album", "x") + "| 2 | ☐ | LOSS | Plain | Album 2 | note | with pipe |\n"
        keys = {key for key, _title, _status, _row in review_checklist.parse(text)["rows"]}
        self.assertIn(review_checklist.key_of("Album", "A | B"), keys)
        self.assertIn(review_checklist.key_of("Album 2", "Plain"), keys)

    def test_header_separator_and_prose_are_not_rows(self) -> None:
        parsed = review_checklist.parse(HEADER + "some prose | with a pipe\n")
        self.assertEqual((parsed["rows"], parsed["table_rows"]), ([], 0))

    def test_status_column_with_checkbox_text(self) -> None:
        parsed = review_checklist.parse(HEADER + "| 1 | ☐ | ☐ 未審 | T | A | |\n")
        self.assertEqual(parsed["rows"][0][2], "未審")


class StoreBase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reports = self.root / "outputs" / "reports"
        self.reports.mkdir(parents=True)
        self.music = self.root / "music"
        self.checklist = self.root / "DF_checklist.md"
        patcher = mock.patch.dict(os.environ, {"LRC_EXPORT_ARCHIVE_DIR": "off"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def report(self, album, stem, name=None, folder=None):
        audio = self.music / album / (stem + ".flac")
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"x")
        lrc = audio.with_suffix(".lrc")
        lrc.write_bytes(b"[00:01.00]one\n")
        data = {"audio_path": str(audio), "output_path": str(lrc), "timing_entries": 1, "duration_seconds": 10.0,
                "assignments": [{"entry": 1, "lrc_tag": "[00:01.00]", "review_required": True, "verification_status": "review-required", "candidates": []}]}
        target = (folder or self.reports)
        target.mkdir(parents=True, exist_ok=True)
        path = target / ((name or stem) + ".align-report.json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def write_checklist(self, *rows, bom=True):
        text = HEADER + "".join(rows)
        self.checklist.write_bytes((("\ufeff" if bom else "") + text).replace("\n", "\r\n").encode("utf-8"))

    def store(self, **kw):
        return review_server.ReviewStore(self.reports, kw.pop("targets", []), checklist=kw.pop("checklist", self.checklist), **kw)

    def names(self, store):
        return sorted(song["song"] for song in store.songs)

    def bump(self):
        info = self.checklist.stat()
        os.utime(self.checklist, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))

    def standard(self):
        self.report("Album A", "01 Mas？uerade", "mas--a1")
        self.report("ツユ - 雨模様", "01. 雨模様", "01. 雨模様--879e1cc984")
        self.report("Album C", "03 Lost Song", "lost--c3")
        self.report("Album D", "unlisted", "unlisted--d4")
        self.report("lyricsee", "DEAREST DROP", "DEAREST DROP--a48d", folder=self.reports / "lyricsee_20261007_traditional")
        self.write_checklist(row(1, "未審", "01 Mas?uerade ", "Album A"), row(2, "PASS", "01. 雨模様", "ツユ - 雨模様"),
                             row(3, "LOSS", "03 Lost Song", "Album C"), row(4, "未審", "Never Aligned", "Album E"))


class FilterTests(StoreBase):
    def test_only_unreviewed_and_loss_are_listed(self) -> None:
        self.standard()
        store = self.store()
        self.assertEqual(len(store.songs), 2)
        listed = {Path(song["report"]).name for song in store.songs}
        self.assertEqual(listed, {"mas--a1.align-report.json", "lost--c3.align-report.json"})
        hidden = {Path(song["report"]).name for song in store.hidden_songs}
        self.assertEqual(hidden, {"01. 雨模様--879e1cc984.align-report.json", "unlisted--d4.align-report.json", "DEAREST DROP--a48d.align-report.json"})
        self.assertEqual([path.name for path in store.excluded], [])  # the checklist hides; it does not "exclude" (bk folder, damaged)

    def test_no_report_notice_in_banner_and_log(self) -> None:
        self.standard()
        store = self.store()
        self.assertIn("未審/LOSS 但沒有報告: 1 (Never Aligned)", store.checklist_notice)
        log = (self.reports.parent / "review-server.log").read_text(encoding="utf-8")
        self.assertIn("未審/LOSS 但沒有報告: 1 (Never Aligned)", log)

    def test_status_edit_hides_and_restores_on_poll(self) -> None:
        self.standard()
        store = self.store()
        self.assertEqual(len(store.songs), 2)
        generation = store.generation
        self.write_checklist(row(1, "PASS", "01 Mas？uerade ", "Album A"), row(3, "LOSS", "03 Lost Song", "Album C"))
        self.bump()
        self.assertNotEqual(store.refresh_if_changed(), generation)
        self.assertEqual([Path(s["report"]).name for s in store.songs], ["lost--c3.align-report.json"])
        self.assertEqual(store.changes_since(generation)[0], "full")
        self.write_checklist(row(1, "未審", "01 Mas？uerade ", "Album A"), row(3, "LOSS", "03 Lost Song", "Album C"))
        self.bump()
        store.refresh_if_changed()
        self.assertEqual(len(store.songs), 2)
        self.assertEqual(store.refresh_if_changed(), store.generation)  # nothing moved since: no reload

    def test_checklist_next_to_songs_still_forces_a_full_reload(self) -> None:
        self.music.mkdir(parents=True)
        self.checklist = self.music / "Album A" / "DF_checklist.md"  # a checklist inside an audio folder must not be taken for a neighbour file
        self.checklist.parent.mkdir(parents=True)
        self.report("Album A", "01 Mas？uerade", "mas--a1")
        self.write_checklist(row(1, "PASS", "01 Mas？uerade", "Album A"))
        store = self.store()
        self.assertEqual(store.songs, [])
        self.write_checklist(row(1, "未審", "01 Mas？uerade", "Album A"))
        self.bump()
        store.refresh_if_changed()
        self.assertEqual(len(store.songs), 1)

    def test_status_override(self) -> None:
        self.standard()
        store = self.store(checklist_statuses=["PASS"])
        self.assertEqual([Path(s["report"]).name for s in store.songs], ["01. 雨模様--879e1cc984.align-report.json"])

    def test_missing_checklist_shows_everything_with_warning(self) -> None:
        self.standard()
        self.checklist.unlink()
        store = self.store()
        self.assertEqual(len(store.songs), 5)
        self.assertIn("已顯示全部歌曲", store.checklist_notice)
        self.assertIn("WARN", (self.reports.parent / "review-server.log").read_text(encoding="utf-8"))
        self.write_checklist(row(1, "PASS", "01 Mas？uerade ", "Album A"))  # appears later: the poll applies it
        store.refresh_if_changed()
        self.assertEqual(len(store.songs), 0)
        self.assertEqual(store.checklist_notice.startswith("清單檔"), False)

    def test_garbage_and_mostly_unparsed_files_fall_back(self) -> None:
        self.standard()
        self.checklist.write_text("nothing useful here\n\x00\x01", encoding="utf-8")
        self.assertEqual(len(self.store().songs), 5)
        self.checklist.write_text(HEADER + row(1, "未審", "01 Mas？uerade", "Album A") + "".join(f"| x{n} | ☐ | PASS | T{n} | A |\n" for n in range(5)), encoding="utf-8")
        store = self.store()
        self.assertEqual(len(store.songs), 5)
        self.assertIn("1/6", store.checklist_notice)
        self.checklist.write_bytes(b"\xff\xfe\x00bad")
        self.assertEqual(len(self.store().songs), 5)

    def test_explicit_targets_bypass_the_filter(self) -> None:
        self.standard()
        hidden = self.reports / "01. 雨模様--879e1cc984.align-report.json"
        store = review_server.ReviewStore(self.reports, [hidden], scan_report_dir=False, checklist=self.checklist)
        self.assertEqual(len(store.songs), 1)
        self.assertEqual(store.checklist_notice, "")
        folder = review_server.ReviewStore(self.reports, [self.reports], scan_report_dir=False, checklist=self.checklist)
        self.assertEqual(len(folder.songs), 5)  # a dragged folder lists everything it holds, unfiltered

    def test_main_passes_the_option_and_the_environment(self) -> None:
        with mock.patch.object(review_server, "run_server") as run:
            with mock.patch.object(sys, "argv", ["review_server.py", "--checklist", "x.md", "--checklist-status", "未審,PASS"]):
                review_server.main()
            self.assertEqual(run.call_args.kwargs["checklist"], Path("x.md"))
            self.assertEqual(run.call_args.kwargs["checklist_statuses"], ["未審", "PASS"])
            with mock.patch.dict(os.environ, {"LRC_REVIEW_CHECKLIST": "env.md"}), mock.patch.object(sys, "argv", ["review_server.py"]):
                review_server.main()
            self.assertEqual(run.call_args.kwargs["checklist"], "env.md")
            self.assertIsNone(run.call_args.kwargs["checklist_statuses"])


    def test_pipe_row_is_missing_only_when_no_candidate_matched(self) -> None:
        self.report("Album", "A", "a--1")
        self.write_checklist("| 1 | ☐ | 未審 | A | B | Album | x |\n")  # candidates: A in folder "B", A|B in folder "Album"
        store = self.store()
        self.assertEqual(len(store.songs), 0)  # the real split is title "A|B" in "Album"; the report is "A": no candidate matches...
        self.assertIn("未審/LOSS 但沒有報告: 1 (A)", store.checklist_notice)
        self.report("B", "A", "a--2")  # ...until a report matches one candidate (title A in folder B)
        store = self.store()
        self.assertEqual(len(store.songs), 1)
        self.assertNotIn("沒有報告", store.checklist_notice)

    def test_report_without_a_row_stays_hidden_but_is_named(self) -> None:
        self.standard()
        store = self.store()
        self.assertIn("沒有清單列: 2 (DEAREST DROP、unlisted)", store.checklist_notice)
        log = (self.reports.parent / "review-server.log").read_text(encoding="utf-8")
        self.assertIn("沒有清單列: 2 (DEAREST DROP、unlisted)", log)
        self.assertNotIn("Lost Song", store.checklist_notice.split("沒有清單列")[1])  # a listed song and a PASS song are not "without a row"
        self.assertNotIn("雨模様", store.checklist_notice.split("沒有清單列")[1])

    def test_imported_song_stays_listed_even_without_a_row_or_as_pass(self) -> None:
        self.standard()
        store = self.store()
        self.assertEqual(len(store.songs), 2)
        self.report("Album New", "01 Fresh", "fresh--f5")
        store.add_target(self.music / "Album New" / "01 Fresh.flac")
        self.assertIn("fresh--f5.align-report.json", {Path(song["report"]).name for song in store.songs})
        store.add_target(self.music / "ツユ - 雨模様" / "01. 雨模様.flac")  # a PASS song re-aligned from the import panel
        listed = {Path(song["report"]).name for song in store.songs}
        self.assertEqual(listed, {"mas--a1.align-report.json", "lost--c3.align-report.json", "fresh--f5.align-report.json", "01. 雨模様--879e1cc984.align-report.json"})
        self.write_checklist(row(1, "未審", "01 Mas？uerade ", "Album A"))  # a later checklist edit keeps them
        self.bump()
        store.refresh_if_changed()
        self.assertEqual(len(store.songs), 3)  # mas (listed) + the two imported; lost, unlisted and DEAREST DROP are hidden
        self.assertEqual(len(store.hidden_songs), 3)

    def test_hidden_songs_get_numbers_no_page_list_can_reach(self) -> None:
        self.standard()
        store = self.store()
        pool, numbers = store.lookup_pool()
        self.assertEqual(len(pool), 5)
        listed = [n for n in numbers if n < review_server.HIDDEN_INDEX_BASE]
        hidden = [n for n in numbers if n >= review_server.HIDDEN_INDEX_BASE]
        self.assertEqual((listed, len(hidden)), ([0, 1], 3))
        for number, song in zip(numbers, pool):
            self.assertEqual(store.cached_song(number)["report"], song["report"])
        self.assertIsNone(store.cached_song(review_server.HIDDEN_INDEX_BASE + 3))
        self.assertIsNone(store.song(2))  # not a hidden song under a listed number
        self.assertEqual(store.absorb_change(hidden[0]), store.generation)


class HiddenAndStubTests(StoreBase):
    def test_all_pass_lists_nothing_and_reports_the_hidden_count_separately(self) -> None:
        self.report("Album A", "01 Mas？uerade", "mas--a1")
        self.report("Album C", "03 Lost Song", "lost--c3")
        self.write_checklist(row(1, "PASS", "01 Mas？uerade", "Album A"), row(2, "PASS", "03 Lost Song", "Album C"))
        store = self.store()
        self.assertEqual((len(store.songs), len(store.excluded), len(store.hidden_songs)), (0, 0, 2))
        server = review_server.http.server.ThreadingHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        server.store, server.token = store, "tok"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), thread.join(timeout=3), server.server_close()))
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request("GET", "/api/excluded", headers={"Host": f"127.0.0.1:{server.server_port}", "X-Review-Token": "tok"})
        payload = json.loads(connection.getresponse().read())
        connection.close()
        self.assertEqual(payload, {"excluded_files": [], "checklist_hidden": 2})
        html = (Path(__file__).resolve().parent / "review_page" / "index.html").read_text(encoding="utf-8")
        self.assertIn("清單裡沒有未審/LOSS 的歌（隱藏 ' + hidden + ' 首）", html)

    def test_a_broken_report_is_never_taken_for_a_checklist_hidden_song(self) -> None:
        self.report("Album A", "01 Mas？uerade", "mas--a1")
        broken = self.reports / "broken--b2.align-report.json"
        broken.write_text("{not json", encoding="utf-8")
        noaudio = self.reports / "noaudio--c3.align-report.json"
        noaudio.write_text(json.dumps({"timing_entries": 1}), encoding="utf-8")
        self.write_checklist(row(1, "PASS", "01 Mas？uerade", "Album A"))
        store = self.store()
        # discovery keeps these two out as damaged (as before the filter); they are not "hidden by the checklist" and not "without a row"
        print("\nexcluded:", ascii([path.name for path in store.excluded]), "hidden:", ascii([Path(s["report"]).name for s in store.hidden_songs]))
        self.assertEqual([path.name for path in store.excluded], ["broken--b2.align-report.json", "noaudio--c3.align-report.json"])
        self.assertEqual([Path(song["report"]).name for song in store.hidden_songs], ["mas--a1.align-report.json"])
        self.assertNotIn("沒有清單列", store.checklist_notice)
        # a report that discovery parsed but that cannot be matched to a row (no audio_path / not an object when applied) stays listed as the stub
        kept, hidden, notice = store._apply_checklist([broken, noaudio], {broken: None, noaudio: {"timing_entries": 1}})
        self.assertEqual((kept, hidden), ([broken, noaudio], []))
        self.assertNotIn("沒有清單列", notice.banner)
        listed = review_server._song_stub(broken, ValueError("x"))
        self.assertTrue(listed["load_error"])


class FocusTests(StoreBase):
    def focus(self, *lines):
        (self.reports.parent / "review_focus.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def bump_focus(self):
        path = self.reports.parent / "review_focus.txt"
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))

    def test_a_listed_song_is_shown_whatever_the_checklist_says_and_named(self) -> None:
        self.standard()
        self.focus("# tonight", "", str(self.music / "ツユ - 雨模様" / "01. 雨模様.flac"), str(self.music / "Album D" / "unlisted.flac"),
                   str(self.music / "Album Z" / "no report yet.flac"))
        store = self.store()
        self.assertEqual(self.names(store), sorted(["01. 雨模様--879e1cc984", "unlisted--d4", "mas--a1", "lost--c3"]))
        self.assertIn("今晚修正：2 首 (01. 雨模様、unlisted)", store.checklist_notice)  # the song without a report is not counted
        self.assertIn("隱藏 1 首", store.checklist_notice)
        log = (self.reports.parent / "review-server.log").read_text(encoding="utf-8")
        self.assertIn("今晚修正：2 首 (01. 雨模様、unlisted)", log)

    def test_a_missing_or_empty_focus_file_changes_nothing(self) -> None:
        self.standard()
        base = self.store()
        self.assertNotIn("今晚修正", base.checklist_notice)
        self.focus("# nothing", "")
        again = self.store()
        self.assertEqual(self.names(again), self.names(base))
        self.assertNotIn("今晚修正", again.checklist_notice)

    def test_editing_the_focus_file_applies_on_the_next_poll(self) -> None:
        self.standard()
        store = self.store()
        self.assertEqual(len(store.songs), 2)
        generation = store.generation
        self.focus(str(self.music / "Album D" / "unlisted.flac"))
        self.assertNotEqual(store.refresh_if_changed(), generation)
        self.assertIn("unlisted--d4", self.names(store))
        generation = store.generation
        self.focus()
        self.bump_focus()
        store.refresh_if_changed()
        self.assertEqual(len(store.songs), 2)
        self.assertNotIn("今晚修正", store.checklist_notice)
        self.assertEqual(store.refresh_if_changed(), store.generation)

    def focus_bytes(self, data: bytes):
        (self.reports.parent / "review_focus.txt").write_bytes(data)

    def test_a_one_shot_read_error_is_retried_by_the_next_poll(self) -> None:
        # a sharing violation (editor, sync client) at the moment of the poll must not freeze the failure state until the file is edited again
        self.standard()
        self.focus(str(self.music / "Album D" / "unlisted.flac"))
        store = self.store()
        self.assertEqual(len(store.songs), 3)
        for target in ("checklist", "focus"):
            with self.subTest(file=target):
                if target == "checklist":
                    self.write_checklist(row(1, "未審", "01 Mas？uerade ", "Album A"), row(3, "PASS", "03 Lost Song", "Album C"))
                    self.bump()
                    real, name = Path.read_text, self.checklist.name
                    blocked = mock.patch.object(Path, "read_text", autospec=True,
                                                side_effect=lambda p, *a, **k: (_ for _ in ()).throw(PermissionError(32, "in use")) if p.name == name else real(p, *a, **k))
                else:
                    self.focus(str(self.music / "Album D" / "unlisted.flac"), str(self.music / "Album C" / "03 Lost Song.flac"))
                    self.bump_focus()
                    real = Path.read_bytes
                    blocked = mock.patch.object(Path, "read_bytes", autospec=True,
                                                side_effect=lambda p, *a, **k: (_ for _ in ()).throw(PermissionError(32, "in use")) if p.name == "review_focus.txt" else real(p, *a, **k))
                with blocked:
                    store.refresh_if_changed()
                self.assertTrue(store.checklist_notice)  # the failure state is shown (checklist unusable / focus line unreadable)
                generation = store.generation
                store.refresh_if_changed()  # a normal poll, no edit: the file is read again
                self.assertNotEqual(store.generation, generation)
                self.assertNotIn("無法使用", store.checklist_notice)
                self.assertNotIn("無法讀取", store.checklist_notice)
        self.assertEqual(self.names(store), sorted(["mas--a1", "unlisted--d4", "lost--c3"]))
        self.assertEqual(store.refresh_if_changed(), store.generation)  # and then it is quiet again

    def test_a_utf16_focus_file_is_read_like_a_utf8_one(self) -> None:
        self.standard()
        line = str(self.music / "Album D" / "unlisted.flac")
        for codec in ("utf-16", "utf-16-be"):  # PowerShell 5.1 writes a little-endian BOM; a big-endian BOM is read too
            with self.subTest(codec=codec):
                data = ("# tonight\r\n" + line + "\r\n").encode("utf-16" if codec == "utf-16" else "utf-16-be")
                self.focus_bytes(data if codec == "utf-16" else b"\xfe\xff" + data)
                store = self.store()
                self.assertIn("unlisted--d4", self.names(store))
                self.assertIn("今晚修正：1 首 (unlisted)", store.checklist_notice)
                self.assertNotIn("無法讀取", store.checklist_notice)
        self.focus_bytes(b"\xff\xfe" + b"\x00\xd8x")  # a lone surrogate: a UTF-16 file that does not decode is named, never silent
        store = self.store()
        self.assertEqual(len(store.songs), 2)
        self.assertIn("重點清單有 1 行無法讀取", store.checklist_notice)

    def test_a_line_in_another_encoding_costs_only_that_line_and_is_named(self) -> None:
        self.standard()
        good = str(self.music / "Album D" / "unlisted.flac")
        bad = str(self.music / "Album D" / "caf") + "\xe9.flac"
        self.focus_bytes(("# tonight\r\n" + good + "\r\n").encode("utf-8") + bad.encode("cp1252") + b"\r\n")
        store = self.store()
        self.assertIn("unlisted--d4", self.names(store))  # the valid line survives
        self.assertIn("今晚修正：1 首 (unlisted)", store.checklist_notice)
        self.assertIn("重點清單有 1 行無法讀取", store.checklist_notice)
        log = (self.reports.parent / "review-server.log").read_text(encoding="utf-8")
        self.assertIn("重點清單有 1 行無法讀取", log)

    def idle_polls(self, store, n=4):
        generations = []
        for _ in range(n):
            store.refresh_if_changed()
            generations.append(store.generation)
        return generations

    def log_text(self):
        log = self.reports.parent / "review-server.log"
        return log.read_text(encoding="utf-8") if log.exists() else ""

    def assert_idle_quiet(self, store):
        generation, log = store.generation, self.log_text()
        self.assertEqual(self.idle_polls(store), [generation] * 4)
        self.assertEqual(self.log_text(), log)  # no new log line either

    def test_idle_polls_stay_quiet_with_a_missing_checklist(self) -> None:
        self.standard()
        self.checklist.unlink()
        store = self.store()
        self.assert_idle_quiet(store)
        self.assertEqual(store._read_failed, set())

    def test_idle_polls_stay_quiet_with_a_folder_at_the_focus_path(self) -> None:
        self.standard()
        (self.reports.parent / "review_focus.txt").mkdir()
        store = self.store()
        self.assertIn("重點清單有 1 行無法讀取", store.checklist_notice)
        self.assert_idle_quiet(store)
        self.assertIn("重點清單有 1 行無法讀取", store.checklist_notice)  # the banner stays

    def test_idle_polls_stay_quiet_with_a_folder_at_the_checklist_path(self) -> None:
        self.standard()
        self.checklist.unlink()
        self.checklist.mkdir()
        store = self.store()
        self.assertIn("已顯示全部歌曲", store.checklist_notice)
        self.assert_idle_quiet(store)

    def test_a_persistent_permission_error_is_retried_three_times_then_goes_quiet(self) -> None:
        self.standard()
        real, name = Path.read_text, self.checklist.name
        denied = mock.patch.object(Path, "read_text", autospec=True,
                                   side_effect=lambda p, *a, **k: (_ for _ in ()).throw(PermissionError(32, "in use")) if p.name == name else real(p, *a, **k))
        with denied:
            store = self.store()
            self.assertIn("已顯示全部歌曲", store.checklist_notice)
            self.assertEqual(store._read_failed, {str(self.checklist)})
            for _ in range(2):  # builds 2 and 3 are the retries
                store.refresh_if_changed()
                self.assertEqual(store._read_failed, {str(self.checklist)})
            store.refresh_if_changed()  # the 4th failed build adopts the real stat
            self.assertEqual(store._read_failed, set())
            self.assert_idle_quiet(store)
        self.assertIn("已顯示全部歌曲", store.checklist_notice)  # the banner stays until the file changes
        self.write_checklist(row(1, "未審", "01 Mas?uerade ", "Album A"))
        self.bump()
        store.refresh_if_changed()  # the file is readable and changed: the list follows it, the count restarts
        self.assertNotIn("已顯示全部歌曲", store.checklist_notice)
        self.assertEqual(store._read_failures, {})

    def test_a_changed_file_gets_a_fresh_retry_budget_after_the_old_one_ran_out(self) -> None:
        self.standard()
        real, name = Path.read_text, self.checklist.name
        def deny(p, *a, **k):
            raise PermissionError(32, "in use")
        def patched(fail):
            return mock.patch.object(Path, "read_text", autospec=True,
                                     side_effect=lambda p, *a, **k: deny(p) if p.name == name and fail() else real(p, *a, **k))
        with patched(lambda: True):
            store = self.store()
            for _ in range(3):
                store.refresh_if_changed()  # 4 failed builds in a row: the budget is gone
            self.assertEqual(store._read_failed, set())
            self.assertEqual(store._read_failures[str(self.checklist)][0], 4)
        shots = []
        self.write_checklist(row(1, "未審", "01 Mas?uerade ", "Album A"))
        self.bump()
        with patched(lambda: not shots and not shots.append(1)):  # the edit's first read hits a one-shot sharing violation
            store.refresh_if_changed()
            self.assertEqual(store._read_failed, {str(self.checklist)})  # a fresh budget: still marked retry
            self.assertEqual(store._read_failures[str(self.checklist)][0], 1)
            store.refresh_if_changed()  # the next poll reads the edited file
        self.assertNotIn("已顯示全部歌曲", store.checklist_notice)
        self.assertEqual(store._read_failures, {})

    def test_a_focus_file_that_cannot_be_opened_is_named(self) -> None:
        self.standard()
        (self.reports.parent / "review_focus.txt").mkdir()  # a folder where the file should be: OSError, not a missing file
        store = self.store()
        self.assertEqual(len(store.songs), 2)
        self.assertIn("重點清單有 1 行無法讀取", store.checklist_notice)

    def test_load_focus_counts_what_it_could_not_read(self) -> None:
        path = self.reports.parent / "review_focus.txt"
        self.assertEqual(review_checklist.load_focus(path), (set(), 0))  # missing: nothing to say
        path.write_bytes("\ufeff# c\r\nD:\\Music\\A\\x.flac\r\n".encode("utf-8") + b"D:\\M\\caf\xe9.flac\r\n")
        keys, skipped = review_checklist.load_focus(path)
        self.assertEqual((len(keys), skipped), (1, 1))

    A = r"D:\Music\Album A\Rain.flac"
    B = r"D:\Music\Album B\Snow.flac"
    SHANGHAI = r"D:\Music\上海\Snow.flac"  # U+4E0A holds the byte 0x0A
    CJK = r"D:\音楽\中島みゆき\時代～ありがとう、さようなら～.flac"

    def keys_of(self, *paths):
        return {review_checklist.audio_key(p) for p in paths}

    def load_bytes(self, data: bytes):
        path = self.reports.parent / "review_focus.txt"
        path.write_bytes(data)
        return review_checklist.load_focus(path)

    def test_whole_file_encodings_are_read_as_they_are(self) -> None:
        lines = [self.A, self.SHANGHAI, self.CJK]
        text = "# tonight\r\n" + "\r\n".join(lines) + "\r\n"
        cases = (
            ("utf-8", text.encode("utf-8")),
            ("utf-8 BOM", b"\xef\xbb\xbf" + text.encode("utf-8")),
            ("utf-8 LF", text.replace("\r\n", "\n").encode("utf-8")),
            ("utf-16le BOM", b"\xff\xfe" + text.encode("utf-16-le")),
            ("utf-16be BOM", b"\xfe\xff" + text.encode("utf-16-be")),
            ("utf-16le no BOM", text.encode("utf-16-le")),
            ("utf-16le no BOM, no final newline", text.rstrip().encode("utf-16-le")),
        )
        for name, data in cases:
            with self.subTest(case=name):
                self.assertEqual(self.load_bytes(data), (self.keys_of(*lines), 0))

    def test_shanghai_path_alone_in_each_whole_file_encoding(self) -> None:
        for name, data in (("utf-8", (self.SHANGHAI + "\r\n").encode("utf-8")), ("utf-16 BOM", (self.SHANGHAI + "\r\n").encode("utf-16"))):
            with self.subTest(case=name):
                self.assertEqual(self.load_bytes(data), (self.keys_of(self.SHANGHAI), 0))

    def test_a_unc_path_and_an_uppercase_extension_are_read(self) -> None:
        self.assertEqual(self.load_bytes(b"\\\\server\\share\\Album B\\Snow.flac\r\nD:\\M\\Album\\LOUD.FLAC\r\n"),
                         (self.keys_of(r"\\server\share\Album B\Snow.flac", r"D:\M\Album\LOUD.FLAC"), 0))

    def test_every_audio_extension_is_a_song_and_anything_else_is_one_unreadable_line(self) -> None:
        for ext in review_checklist.AUDIO_EXTENSIONS:
            with self.subTest(ext=ext):
                self.assertEqual(self.load_bytes(("D:\\M\\Album\\x" + ext + "\n").encode("utf-8")), (self.keys_of("D:\\M\\Album\\x" + ext), 0))
        self.assertEqual(self.load_bytes(b"D:\\M\\Album\\x.txt\nD:\\M\\Album\\y\n"), (set(), 2))

    def test_a_truncated_path_never_gives_a_key(self) -> None:
        for name, data in (("cut extension", b"D:\\Music\\Album A\\Rain.fl\n"), ("cut folder", b"D:\\Music\n"), ("no newline, cut", b"D:\\Music\\Album A\\Ra"),
                           ("cut in the middle of a CJK char", (self.SHANGHAI + "\n").encode("utf-8")[:-8]),
                           ("relative", b"Album A\\Rain.flac\n"), ("drive only", b"D:\\\n")):
            with self.subTest(case=name):
                keys, unreadable = self.load_bytes(data)
                self.assertEqual((keys, unreadable), (set(), 1))

    def test_a_mixed_file_keeps_its_utf8_lines_and_never_builds_a_partial_key(self) -> None:
        a, b, c = self.A, self.B, r"D:\Music\Album C\Hail.flac"
        want = self.keys_of(a, c)
        cases = (
            ("utf-8 then utf-16le append, then utf-8", (a + "\r\n").encode() + (b + "\r\n").encode("utf-16-le") + (c + "\r\n").encode()),
            ("utf-8 then a CJK utf-16le append", (a + "\r\n").encode() + (self.SHANGHAI + "\r\n").encode("utf-16-le") + (c + "\r\n").encode()),
            ("utf-8 no final newline then utf-16le append", (a + "\n").encode() + (c + "\n").encode() + b"D:\\Music\\A\\one.flac" + (b + "\r\n").encode("utf-16-le")),
            ("stray NUL inside a utf-8 line", (a + "\n").encode() + b"D:\\M\\X\\x\x00.flac\n" + (c + "\n").encode()),
            ("latin-1 line between utf-8 lines", (a + "\n").encode() + b"D:\\M\\caf\xe9.flac\n" + (c + "\n").encode()),
        )
        for name, data in cases:
            with self.subTest(case=name):
                keys, unreadable = self.load_bytes(data)
                self.assertGreater(unreadable, 0)
                self.assertTrue(keys <= self.keys_of(a, b, c, self.SHANGHAI), keys)  # nothing that was never a whole path
        keys, unreadable = self.load_bytes(cases[0][1])
        self.assertEqual((keys, unreadable), (want, 1))  # the utf-16le line is the one lost line; the NUL its terminator leaves on the next line is dropped
        keys, unreadable = self.load_bytes(cases[3][1])
        self.assertEqual((keys, unreadable), (want, 1))
        keys, unreadable = self.load_bytes(cases[4][1])
        self.assertEqual((keys, unreadable), (want, 1))

    def test_a_utf16_file_with_a_utf8_append_keeps_the_utf8_line(self) -> None:
        # BOM or no BOM, then UTF-8 lines of even and odd total length: the UTF-16 decode is not accepted (a line gives no key), the file is read as UTF-8
        a = r"D:\M\A\a.flac"
        head16 = (a + "\r\n").encode("utf-16-le")
        for label, head in (("bom", b"\xff\xfe" + head16), ("no bom", head16)):
            for tail in (b"D:\\M\\C\\c.flac\r\n", b"D:\\M\\C\\cc.flac\r\n"):
                with self.subTest(head=label, tail=tail):
                    keys, unreadable = self.load_bytes(head + tail)
                    self.assertEqual(keys, self.keys_of(tail.decode().strip()))
                    self.assertGreater(unreadable, 0)
        clean = b"\xff\xfe" + (a + "\r\nD:\\M\\B\\b.flac\r\n").encode("utf-16-le")  # a clean UTF-16 file is still accepted whole
        self.assertEqual(self.load_bytes(clean), (self.keys_of(a, r"D:\M\B\b.flac"), 0))

    def test_the_probe_byte_strings_of_the_earlier_reviews_never_give_a_wrong_key(self) -> None:
        a, b, c, d, e = (r"D:\M\%s\%s.flac" % (x, x.lower()) for x in "ABCDE")
        u8, u16 = (lambda s: s.encode("utf-8")), (lambda s: s.encode("utf-16-le"))
        probes = (
            u8(a + "\r\n") + u8(r"D:\M\X\x") + b"\x00" + u8(".flac\r\n") + u8(c + "\r\n") + u8(d + "\r\n") + u16(e + "\r\n"),
            u8(a[:-5]) + u16(b + "\r\n") + u16(c + "\r\n"),  # a utf-8 line with no newline, then appends
            u8(a) + u16(b + "\r\n") + u16(c + "\r\n"),
            u16("上海\r\n") + u16(b + "\r\n") + u8(c + "\n"),
            u8(a + "\r\n") + u16(self.SHANGHAI),  # unterminated utf-16 line, 0x0A inside a code unit
            b"\xff\xfe" + u16(a + "\r\n" + b + "\r\n") + u8(c + "\r\n"),
            b"\xff\xfe" + u16(self.SHANGHAI + "\r\n") + u8(c + "\r\n"),
        )
        whole = self.keys_of(a, b, c, d, e, self.SHANGHAI)
        for number, data in enumerate(probes):
            with self.subTest(probe=number):
                keys, unreadable = self.load_bytes(data)
                self.assertTrue(keys <= whole, keys)
                self.assertGreater(unreadable, 0)
        keys, _ = self.load_bytes(probes[0])  # the valid UTF-8 lines around the stray NUL are kept
        self.assertEqual(keys, self.keys_of(a, c, d))
        keys, _ = self.load_bytes(probes[5])  # odd total length: the whole decode fails, the appended UTF-8 line is still read
        self.assertEqual(keys, self.keys_of(c))

    def test_a_mixed_writer_focus_file_names_its_lost_line_in_the_banner(self) -> None:
        self.standard()
        path = self.reports.parent / "review_focus.txt"
        path.write_bytes((str(self.music / "Album D" / "unlisted.flac") + "\r\n").encode("utf-8") + b"not a path\r\n")
        store = self.store()
        self.assertIn("unlisted--d4", self.names(store))
        self.assertIn("重點清單有 1 行無法讀取", store.checklist_notice)

    def test_a_dragged_target_ignores_the_focus_file_like_the_checklist(self) -> None:
        self.standard()
        self.focus(str(self.music / "Album D" / "unlisted.flac"))
        folder = review_server.ReviewStore(self.reports, [self.reports], scan_report_dir=False, checklist=self.checklist)
        self.assertEqual(len(folder.songs), 5)
        self.assertNotIn("今晚修正", folder.checklist_notice)


class ConfigTests(StoreBase):
    def test_read_config_takes_the_first_real_line(self) -> None:
        cfg = self.root / "review_checklist.cfg"
        self.assertIsNone(review_checklist.read_config(self.root))
        cfg.write_bytes("\ufeff# the checklist\r\n\r\n  D:\\x\\DF_checklist.md  \r\nignored\r\n".encode("utf-8"))
        self.assertEqual(review_checklist.read_config(self.root), "D:\\x\\DF_checklist.md")
        cfg.write_text("# only a comment\n\n", encoding="utf-8")
        self.assertIsNone(review_checklist.read_config(self.root))

    def run_main(self, argv):
        with mock.patch.object(review_server, "run_server") as run, mock.patch.object(sys, "argv", ["review_server.py", *argv]):
            review_server.main()
        return run.call_args.kwargs["checklist"]

    def test_the_option_beats_the_environment_beats_the_cfg(self) -> None:
        (self.root / "review_checklist.cfg").write_text(str(self.checklist) + "\n", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "LRC_REVIEW_CHECKLIST"}
        with mock.patch.object(review_server, "INSTALL_ROOT", self.root), mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(self.run_main([]), str(self.checklist))
            with mock.patch.dict(os.environ, {"LRC_REVIEW_CHECKLIST": "env.md"}):
                self.assertEqual(self.run_main([]), "env.md")
                self.assertEqual(self.run_main(["--checklist", "arg.md"]), Path("arg.md"))
        with mock.patch.object(review_server, "INSTALL_ROOT", self.root / "nowhere"), mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNone(self.run_main([]))

    def test_a_running_server_without_the_option_filters_after_a_hot_update(self) -> None:
        """The 58400 server was started without --checklist. The hot update starts the replacement with the same argument list (and the same
        environment), and the replacement reads review_checklist.cfg itself, so the filter is active after the update with no restart."""
        self.standard()
        argv = ["--report-dir", str(self.reports)]  # what Review LRC.bat passed when it found no checklist
        env = {k: v for k, v in os.environ.items() if k != "LRC_REVIEW_CHECKLIST"}
        with mock.patch.dict(os.environ, env, clear=True):
            old = review_server.ReviewStore(self.reports, [], checklist=None)
            self.assertEqual(len(old.songs), 5)  # the old process: everything listed
            server = mock.Mock(server_port=58400, token="tok")
            updater = review_server.review_hot_update.HotUpdater(server, argv=argv, start=False)
            with mock.patch.object(review_server.review_hot_update.subprocess, "Popen") as popen:
                updater._spawn(self.root)
            command = popen.call_args.args[0]
            self.assertNotIn("--checklist", command)  # argv is kept as it was: the update adds nothing
            (self.root / "review_checklist.cfg").write_text(str(self.checklist) + "\n", encoding="utf-8")  # the ship step writes it
            with mock.patch.object(review_server, "INSTALL_ROOT", self.root), mock.patch.object(review_server, "run_server") as run, \
                    mock.patch.object(sys, "argv", ["review_server.py", *command[2:]]):
                review_server.main()
            kwargs = run.call_args.kwargs
            self.assertEqual(kwargs["checklist"], str(self.checklist))
            new = review_server.ReviewStore(self.reports, [], checklist=kwargs["checklist"])
            print("\nhot update without --checklist: before", len(old.songs), "after", len(new.songs))
            self.assertEqual(len(new.songs), 2)
            self.assertEqual(len(new.hidden_songs), 3)


class DuplicateKeyTests(StoreBase):
    def test_a_key_on_a_shown_and_a_hidden_row_is_listed_and_named(self) -> None:
        # the reviewer's probe: two albums, a Disc 1 folder each, the same track name
        self.report("AlbumA/Disc 1", "01. Intro", "intro-a1")
        self.report("AlbumB/Disc 1", "01. Intro", "intro-b1")
        self.report("Album D", "plain", "plain--d")
        self.write_checklist(row(1, "未審", "01. Intro", "Disc 1"), row(2, "PASS", "01. Intro", "Disc 1"), row(3, "PASS", "plain", "Album D"))
        store = self.store()
        print("\nduplicate key songs:", ascii(self.names(store)), "banner:", ascii(store.checklist_notice))
        self.assertEqual(self.names(store), ["intro-a1", "intro-b1"])  # both Disc 1 reports are listed (safe side); the plain PASS one is hidden
        self.assertIn("清單重複鍵：1 (01. Intro)", store.checklist_notice)
        log = (self.reports.parent / "review-server.log")
        if log.exists():
            self.assertIn("清單重複鍵：1", log.read_text(encoding="utf-8"))

    def test_two_shown_rows_under_one_key_need_two_reports(self) -> None:
        self.report("AlbumA/Disc 1", "01. Intro", "intro-a1")
        self.write_checklist(row(1, "未審", "01. Intro", "Disc 1"), row(2, "未審", "01. Intro", "Disc 1"))
        store = self.store()
        self.assertIn("未審/LOSS 但沒有報告: 1 (01. Intro)", store.checklist_notice)
        self.report("AlbumB/Disc 1", "01. Intro", "intro-b1")
        self.assertNotIn("沒有報告", self.store().checklist_notice)

    def test_alternative_keys_are_matched_not_taken_greedily(self) -> None:
        self.report("Disc 1", "A｜B", "ab")  # full-width bar: Windows has no | in a file name, NFKC folds it to |
        self.report("B", "A", "a")
        self.write_checklist(row(1, "未審", "A|B", "Disc 1"), row(2, "未審", "A", "B"))
        self.assertNotIn("沒有報告", self.store().checklist_notice)

    def test_a_row_with_no_report_is_still_named(self) -> None:
        self.report("Disc 1", "A｜B", "ab")  # full-width bar: Windows has no | in a file name, NFKC folds it to |
        self.write_checklist(row(1, "未審", "A|B", "Disc 1"), row(2, "未審", "A", "B"), row(3, "未審", "Zed", "Disc 9"))
        notice = self.store().checklist_notice
        self.assertIn("沒有報告: 2", notice)
        self.assertIn("Zed", notice)

    def test_no_clash_no_mention(self) -> None:
        self.standard()
        self.assertNotIn("重複鍵", self.store().checklist_notice)
        info = review_checklist.load(self.checklist)
        self.assertEqual(info["conflicts"], {})

    def test_same_status_twice_is_not_a_clash(self) -> None:
        self.report("Album A", "01 Song", "s1")
        self.write_checklist(row(1, "未審", "01 Song", "Album A"), row(2, "LOSS", "01 Song", "Album A"))
        self.assertEqual(review_checklist.load(self.checklist)["conflicts"], {})


class NoticeSwapTests(StoreBase):
    """The banner and log describe the list they were built with: they are swapped in with it, and a dropped scan leaves them alone."""

    def log_lines(self):
        text = (self.reports.parent / "review-server.log").read_text(encoding="utf-8")
        return [line for line in text.splitlines() if " checklist " in line]

    def test_a_scan_that_is_dropped_never_touches_the_banner_or_the_log(self) -> None:
        self.standard()
        store = self.store()
        first = store.checklist_notice
        self.assertIn("2 首（隱藏 3 首）", first)
        # the poll sees a new checklist (A: 1 listed); while A is still building, an import reload (B) sees yet another one (3 listed)
        self.write_checklist(row(1, "PASS", "01 Mas？uerade ", "Album A"), row(3, "LOSS", "03 Lost Song", "Album C"))
        self.bump()
        original, seen = store._apply_checklist, []

        def interleaved(reports, parsed):
            result = original(reports, parsed)
            if not seen:
                seen.append(store.checklist_notice)  # A has computed its notice: the shared banner must still be the old list's
                self.write_checklist(row(1, "未審", "01 Mas？uerade ", "Album A"), row(2, "未審", "01. 雨模様", "ツユ - 雨模様"), row(3, "未審", "03 Lost Song", "Album C"))
                self.bump()
                store.reload()  # B: runs to its end and swaps its list in
            return result

        with mock.patch.object(store, "_apply_checklist", side_effect=interleaved):
            generation = store.generation
            self.assertEqual(store.refresh_if_changed(), generation)  # A's swap is dropped (the epoch moved)
        self.assertEqual(seen, [first])
        self.assertEqual(len(store.songs), 3)
        self.assertIn("3 首（隱藏 2 首）", store.checklist_notice)
        lines = self.log_lines()
        print("\nlog:", ascii([line.split(" checklist ", 1)[1] for line in lines]))
        self.assertEqual(len(lines), 2)  # the first load and B; the dropped scan A logged nothing
        self.assertFalse(any("1 首（隱藏 4 首）" in line for line in lines))
        self.assertIn("3 首（隱藏 2 首）", lines[-1])

    def test_a_scan_that_is_adopted_swaps_the_banner_in_with_its_list(self) -> None:
        self.standard()
        store = self.store()
        self.write_checklist(row(1, "PASS", "01 Mas？uerade ", "Album A"), row(3, "LOSS", "03 Lost Song", "Album C"))
        self.bump()
        before = store.checklist_notice
        original, seen = store._apply_checklist, []

        def watch(reports, parsed):
            result = original(reports, parsed)
            seen.append((store.checklist_notice, len(store.songs)))
            return result

        with mock.patch.object(store, "_apply_checklist", side_effect=watch):
            store.refresh_if_changed()
        self.assertEqual(seen, [(before, 2)])  # still the old list and its banner while the new one was being built
        self.assertEqual(len(store.songs), 1)
        self.assertIn("1 首（隱藏 4 首）", store.checklist_notice)

    def test_a_flagged_title_belongs_to_the_list_it_was_found_in(self) -> None:
        self.standard()
        store = self.store()
        with store.lock:
            store._promote_flagged(review_server.HIDDEN_INDEX_BASE)
        self.assertEqual(len(store._flagged_titles), 1)
        self.assertIn("手機標記：1 首", store.checklist_notice)
        store.reload()  # a rebuild without the flag on disk: the old title is gone with the old list
        self.assertEqual(store._flagged_titles, [])
        self.assertNotIn("手機標記", store.checklist_notice)


class HttpLoopTests(StoreBase):
    def get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request("GET", path, headers={"Host": f"127.0.0.1:{self.server.server_port}", "X-Review-Token": "tok"})
        response = connection.getresponse()
        data = json.loads(response.read())
        connection.close()
        return data

    def test_list_before_and_after_a_checklist_edit(self) -> None:
        self.standard()
        store = self.store()
        self.server = review_server.http.server.ThreadingHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        self.server.store, self.server.token = store, "tok"
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (self.server.shutdown(), thread.join(timeout=3), self.server.server_close()))
        before = sorted(item["song"] for item in self.get("/api/songs"))
        version = self.get("/api/version")
        self.assertIn("只顯示清單", version["checklist_notice"])
        self.write_checklist(row(1, "PASS", "01 Mas？uerade ", "Album A"), row(2, "未審", "01. 雨模様", "ツユ - 雨模様"),
                             row(3, "LOSS", "03 Lost Song", "Album C"))
        self.bump()
        after_version = self.get(f"/api/version?since={version['generation']}")
        self.assertEqual(after_version["change"]["kind"], "full")
        after = sorted(item["song"] for item in self.get("/api/songs"))
        print("\nHTTP before:", ascii(before), "\nHTTP after: ", ascii(after))
        self.assertEqual(len(before), 2)
        self.assertEqual(len(after), 2)
        self.assertNotEqual(before, after)
        self.assertNotIn("沒有報告", after_version["checklist_notice"])

    def serve(self, store):
        self.server = review_server.http.server.ThreadingHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        self.server.store, self.server.token = store, "tok"
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (self.server.shutdown(), thread.join(timeout=3), self.server.server_close()))

    def call(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        headers = {"Host": f"127.0.0.1:{self.server.server_port}", "X-Review-Token": "tok"}
        if body is not None:
            headers.update({"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.server.server_port}"})
        connection.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        response = connection.getresponse()
        data = json.loads(response.read())
        connection.close()
        return response.status, data

    def test_phone_lookup_finds_hidden_songs_and_can_flag_them(self) -> None:
        self.standard()
        store = self.store()
        self.serve(store)
        listed = {item["index"]: item["song"] for item in self.get("/api/songs")}
        self.assertEqual(sorted(listed), [0, 1])
        status, shown = self.call("GET", "/api/remote/lookup?file=" + urllib.parse.quote("01 Mas？uerade.flac"))
        self.assertEqual((status, shown["index"]), (200, 1))  # lost--c3 is 0, mas--a1 is 1
        status, hidden = self.call("GET", "/api/remote/lookup?file=" + urllib.parse.quote("01. 雨模様.flac"))  # PASS: hidden from the list, still found
        self.assertEqual(status, 200)
        self.assertGreaterEqual(hidden["index"], review_server.HIDDEN_INDEX_BASE)
        self.assertNotIn(hidden["index"], listed)
        self.assertEqual(self.call("GET", "/api/remote/lookup?file=nothing.flac")[0], 404)
        row_ = store.cached_song(hidden["index"])["rows"][0]
        status, flagged = self.call("POST", f"/api/song/{hidden['index']}/flag", {
            "song_id": hidden["song_id"], "flag_id": "flag-hidden-0001", "line_key": row_["line_key"], "entry": row_["entry"],
            "position_s": 1.0, "lrc_sha256": hidden["lrc_sha256"], "device": "test"})
        self.assertEqual((status, flagged.get("duplicate")), (200, False))
        # The flag is a line waiting for the reviewer: the hidden song joins the list, the page lists bump, the banner names it.
        generation = flagged["generation"]
        self.assertGreater(generation, 0)
        names = sorted(item["song"] for item in self.get("/api/songs"))
        self.assertEqual(len(names), 3)
        self.assertIn("01. 雨模様--879e1cc984", names)
        self.assertEqual(self.get(f"/api/version?since={generation - 1}")["change"]["kind"], "full")
        self.assertIn("手機標記：1 首（01. 雨模様）", self.get("/api/version")["checklist_notice"])
        self.assertIn("手機標記：1 首（01. 雨模様）", (self.reports.parent / "review-server.log").read_text(encoding="utf-8"))
        self.assertEqual(store.hidden_count(), 2)
        # a rebuild keeps it while the flag is open, and the checklist rules again once it is resolved
        store.reload()
        self.assertEqual(len(store.songs), 3)
        self.assertIn("手機標記：1 首", store.checklist_notice)
        number = next(item["index"] for item in self.get("/api/songs") if item["song"].startswith("01. 雨模様"))
        status, _ = self.call("POST", f"/api/song/{number}/flag-resolve", {"song_id": hidden["song_id"], "flag_id": "flag-hidden-0001"})
        self.assertEqual(status, 200)
        store.reload()
        self.assertEqual(len(store.songs), 2)
        self.assertEqual(len(store.hidden_songs), 3)
        self.assertNotIn("手機標記", store.checklist_notice)



    def flag_hidden(self, shown, flag_id, number=None):
        row_ = shown["_row"]
        return self.call("POST", f"/api/song/{shown['index'] if number is None else number}/flag", {
            "song_id": shown["song_id"], "flag_id": flag_id, "line_key": row_["line_key"], "entry": row_["entry"],
            "position_s": 1.0, "lrc_sha256": shown["lrc_sha256"], "device": "test"})

    def lookup(self, name):
        status, shown = self.call("GET", "/api/remote/lookup?file=" + urllib.parse.quote(name))
        self.assertEqual(status, 200)
        shown["_row"] = self.server.store.cached_song(shown["index"])["rows"][0]  # kept: the song may be listed under another number by the time it is flagged
        return shown

    def test_hidden_numbers_stay_valid_after_another_hidden_song_is_flagged(self) -> None:
        self.standard()
        store = self.store()
        self.serve(store)
        first, second = self.lookup("01. 雨模様.flac"), self.lookup("unlisted.flac")
        self.assertGreaterEqual(min(first["index"], second["index"]), review_server.HIDDEN_INDEX_BASE)
        status, answer = self.flag_hidden(first, "flag-first-0001")
        self.assertEqual((status, answer.get("duplicate")), (200, False))
        # the second phone still holds the number its lookup handed out: its flag is recorded, not refused as read-only
        status, answer = self.flag_hidden(second, "flag-second-0001")
        print("\nsecond flag with its old number:", status, ascii(answer))
        self.assertEqual((status, answer.get("duplicate")), (200, False))
        self.assertEqual(sorted(item["song"] for item in self.get("/api/songs")), ["01. 雨模様--879e1cc984", "lost--c3", "mas--a1", "unlisted--d4"])
        # a number that no longer names a hidden song (the promoted one, or out of range) is song_changed, never read-only
        for number in (first["index"], review_server.HIDDEN_INDEX_BASE + 99):
            status, answer = self.flag_hidden(first, "flag-first-0002", number)
            self.assertEqual((status, answer.get("code")), (409, "song_changed"), number)
        # the lookup no longer offers the promoted songs under the hidden numbers
        pool, numbers = store.lookup_pool()
        self.assertEqual(sorted(n for n in numbers if n >= review_server.HIDDEN_INDEX_BASE), [review_server.HIDDEN_INDEX_BASE + 1])  # DEAREST DROP: the one hidden song left, still under its old number
        self.assertEqual(self.lookup("unlisted.flac")["index"], next(item["index"] for item in self.get("/api/songs") if item["song"].startswith("unlisted")))

    def test_banner_and_log_count_every_promoted_song_once(self) -> None:
        self.standard()
        store = self.store()
        self.serve(store)
        self.assertIn("只顯示清單 未審/LOSS 的歌：2 首（隱藏 3 首）", store.checklist_notice)
        self.assertEqual(self.flag_hidden(self.lookup("01. 雨模様.flac"), "flag-a-0001")[0], 200)
        self.assertEqual(self.flag_hidden(self.lookup("unlisted.flac"), "flag-b-0001")[0], 200)
        notice = self.get("/api/version")["checklist_notice"]
        print("\nnotice:", ascii(notice))
        self.assertIn("只顯示清單 未審/LOSS 的歌：4 首（隱藏 1 首）", notice)
        self.assertEqual(notice.count("手機標記"), 1)
        self.assertIn("手機標記：2 首（01. 雨模様、unlisted）", notice)
        last = (self.reports.parent / "review-server.log").read_text(encoding="utf-8").strip().splitlines()[-1]
        self.assertIn("4 首（隱藏 1 首）", last)
        self.assertIn("手機標記：2 首（01. 雨模様、unlisted）", last)
        store.reload()  # a full rebuild says the same
        self.assertEqual(len(store.songs), 4)
        self.assertEqual(store.hidden_count(), 1)
        self.assertIn("4 首（隱藏 1 首）", store.checklist_notice)
        self.assertEqual(store.checklist_notice.count("手機標記"), 1)

    def test_a_flag_does_not_swallow_a_checklist_edit_or_new_report_that_came_before_it(self) -> None:
        self.standard()
        store = self.store()
        self.write_checklist(row(1, "PASS", "01 Mas？uerade ", "Album A"), row(2, "PASS", "01. 雨模様", "ツユ - 雨模様"),
                             row(3, "LOSS", "03 Lost Song", "Album C"), row(5, "未審", "New One", "Album N"))
        self.bump()
        self.report("Album N", "New One", "new--z9")
        with store.lock:
            promoted = store._promote_flagged(review_server.HIDDEN_INDEX_BASE)  # what a phone flag does through absorb_change
        self.assertEqual(promoted, store.generation)
        self.assertGreater(store.refresh_if_changed(), promoted)  # the poll still sees the checklist edit and the new report
        names = self.names(store)
        print("\nafter the flag and one poll:", ascii(names))
        self.assertNotIn("mas--a1", names)  # the checklist edit was applied by the poll
        self.assertIn("new--z9", names)  # so was the new report


class PageLogicTests(unittest.TestCase):
    """The page's small pure functions, taken from index.html itself and run through node."""
    @staticmethod
    def run_node(functions, script):
        html = (Path(__file__).resolve().parent / "review_page" / "index.html").read_text(encoding="utf-8").replace("\r\n", "\n")
        source = ""
        for name in functions:
            match = re.search(r"^  function %s\(.*?(?:^  }$|\}$)" % name, html, re.M | re.S)
            source += match.group(0) + "\n"
        flags = 0x08000000 if os.name == "nt" else 0
        result = subprocess.run(["node", "-"], input=source + script, capture_output=True, text=True, encoding="utf-8", creationflags=flags)
        if result.returncode:
            raise AssertionError(result.stderr)
        return json.loads(result.stdout)

    def test_empty_text_in_every_case(self) -> None:
        got = self.run_node(["emptyTextFor"], "console.log(JSON.stringify([emptyTextFor([], 0), emptyTextFor([], 7), emptyTextFor(['a.json'], 0), emptyTextFor(['a.json', 'b.json'], 220)]));")
        print("\nempty texts:", ascii(got))
        self.assertEqual(got[0], "沒有歌曲：這次沒有找到對齊報告。")
        self.assertEqual(got[1], "清單裡沒有未審/LOSS 的歌（隱藏 7 首）")
        self.assertNotIn("隱藏", got[2])
        self.assertIn("2 份報告被略過", got[3])  # the mixed case names both: the bk/damaged reports and what the checklist hid
        self.assertIn("a.json、b.json", got[3])
        self.assertIn("220 首被清單隱藏", got[3])

    def test_a_closed_banner_stays_closed_until_its_text_changes(self) -> None:
        got = self.run_node(["shownChecklistNotice"], """console.log(JSON.stringify([
          shownChecklistNotice('A', undefined), shownChecklistNotice('A', 'A'), shownChecklistNotice('A；手機標記：1 首（x）', 'A'), shownChecklistNotice('', 'A'), shownChecklistNotice('A', '')]));""")
        self.assertEqual(got, ["A", "", "A；手機標記：1 首（x）", "", "A"])
        html = (Path(__file__).resolve().parent / "review_page" / "index.html").read_text(encoding="utf-8")
        self.assertIn("state.checklistClosed = state.checklistNotice; state.checklistNotice = '';", html)  # the close button remembers the text it closed
        self.assertIn("shownChecklistNotice(incoming, state.checklistClosed)", html)  # every load goes through it
        self.assertIn("state.checklistClosed = keptChecklistClosed(incoming, state.checklistClosed)", html)  # ...and forgets a closed text once it is gone or different

    def test_a_closed_warning_that_comes_back_is_shown_again(self) -> None:
        got = self.run_node(["shownChecklistNotice", "keptChecklistClosed"], """let closed = 'W', out = [];
          for (const incoming of ['W', 'S', 'W', 'W', '', 'W']) { out.push(shownChecklistNotice(incoming, closed)); closed = keptChecklistClosed(incoming, closed); }
          console.log(JSON.stringify(out));""")
        print("\nclosed W, then W S W W '' W:", ascii(got))
        self.assertEqual(got, ["", "S", "W", "W", "", "W"])  # W is hidden while it is the closed text, shown again once S (or nothing) replaced it


if __name__ == "__main__":
    unittest.main()
