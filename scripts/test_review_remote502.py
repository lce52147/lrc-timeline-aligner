from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import review_server
import test_review_checklist as tc

FLAGS = 0x08000000 | 0x00004000 if os.name == "nt" else 0
LRC_TEXT = "[00:01.00]one\r\n[00:02.50]two"


class PageTests(unittest.TestCase):
    def test_remote_load_and_rollback_page_scenarios(self) -> None:
        result = subprocess.run(["node", str(SCRIPTS / "test_review_remote502.js")], capture_output=True, text=True, encoding="utf-8", creationflags=FLAGS, timeout=120, stdin=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("review remote502 page tests: PASS", result.stdout)


class BacklogTests(unittest.TestCase):
    def test_listen_backlog_holds_a_proxy_burst(self) -> None:
        """A reverse proxy (tailscale serve over HTTP/2) opens ~40 backend connections at once; with the default backlog of 5 the surplus is refused (a 502)."""
        self.assertGreaterEqual(review_server.ReviewHTTPServer.request_queue_size, 64)
        server = review_server.ReviewHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        self.addCleanup(server.server_close)
        clients = []
        try:
            for _ in range(42):   # nothing accepts yet: every one of them sits in the backlog
                client = socket.create_connection(("127.0.0.1", server.server_port), timeout=3)
                clients.append(client)
        finally:
            for client in clients:
                client.close()
        self.assertEqual(len(clients), 42)


class RollbackBase(tc.StoreBase):
    def setUp(self) -> None:
        super().setUp()
        try:
            import mutagen.flac  # noqa: F401
        except ImportError:
            self.skipTest("needs mutagen")
        self.server = None

    def tearDown(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.thread.join(timeout=3)
            self.server.server_close()

    def flac(self, album, stem, lyrics=None):
        import mutagen.flac
        audio = self.music / album / (stem + ".flac")
        audio.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([review_server.runtime_paths.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "flac", str(audio)],
                       check=True, creationflags=FLAGS, stdin=subprocess.DEVNULL)
        if lyrics is not None:
            tags = mutagen.flac.FLAC(str(audio))
            tags["lyrics"] = lyrics
            tags.save()
        return audio

    def report_for(self, audio, name, lrc=None):
        """An exported song: the report points at the LRC beside the audio, which is gone unless ``lrc`` is given."""
        output = audio.with_suffix(".lrc")
        if lrc is not None:
            output.write_bytes(lrc)
        data = {"audio_path": str(audio), "output_path": str(output), "timing_entries": 2, "duration_seconds": 10.0,
                "assignments": [{"entry": 1, "lrc_tag": "[00:01.00]", "review_required": True, "verification_status": "review-required", "candidates": []},
                                {"entry": 2, "lrc_tag": "[00:02.50]", "review_required": True, "verification_status": "review-required", "candidates": []}]}
        path = self.reports / (name + ".align-report.json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return path, output

    def serve(self, store):
        self.store = store
        self.server = review_server.ReviewHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        self.server.store = store
        self.server.token = "tok"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"127.0.0.1:{self.server.server_port}"

    def call(self, method, path, payload=None, headers=None):
        body = json.dumps(payload).encode() if payload is not None else None
        head = {"Host": self.base, "X-Review-Token": "tok", "Origin": f"http://{self.base}"}
        if body is not None:
            head["Content-Type"] = "application/json"
        head.update(headers or {})
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request(method, path, body=body, headers={k: v for k, v in head.items() if v is not None})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        try:
            return response.status, json.loads(data)
        except ValueError:
            return response.status, data

    def rollback(self, index=0, **extra):
        song = self.store.cached_song(index)
        return self.call("POST", f"/api/song/{index}/rollback", {"song_id": song["report"], **extra})

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RollbackTests(RollbackBase):
    def test_exported_song_gets_its_lrc_back_and_is_pending_again(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        _report, output = self.report_for(audio, "song")
        self.assertFalse(output.exists())
        self.serve(self.store())
        self.assertEqual(self.store.songs[0]["read_only_reason"], "lrc-exported")
        before = self.sha(audio)
        status, check = self.rollback(check=True)
        self.assertEqual((status, check["lines"], check["lrc_exists"], check["audio"]), (200, 2, False, "song.flac"))
        self.assertFalse(output.exists(), "a check writes nothing")
        status, result = self.rollback()
        self.assertEqual(status, 200, result)
        self.assertEqual(output.read_bytes(), b"[00:01.00]one\n[00:02.50]two\n")   # the embedded text, UTF-8 without BOM, LF, one final line break
        self.assertEqual(self.sha(audio), before, "the audio is never touched")
        self.assertIsNone(result["backup"])
        self.assertEqual([p.name for p in output.parent.glob("*.bak")], [])
        self.assertFalse(result["song"]["read_only"])
        self.assertEqual(len(result["song"]["rows"]), 2)
        status, detail = self.call("GET", "/api/song/0")
        self.assertEqual((status, len(detail["rows"]), detail["read_only"], detail["manual_edited"]), (200, 2, False, False))
        log = (self.reports.parent / "export.log").read_text(encoding="utf-8").splitlines()[-1].split("\t")
        self.assertEqual(log[2], "rollback")
        self.assertEqual(log[3], str(output))

    def test_existing_lrc_is_backed_up_replaced_and_the_call_is_idempotent(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        old = b"[00:01.00]one\n[00:02.50]two (edited)\n"
        _report, output = self.report_for(audio, "song", old)
        legacy = output.with_name(output.name + ".pre-rollback-" + hashlib.sha256(old).hexdigest()[:8] + ".bak")
        stale = b"stale legacy backup bytes"
        legacy.write_bytes(stale)
        self.serve(self.store())
        status, result = self.rollback()
        self.assertEqual(status, 200, result)
        backup = output.with_name(output.name + ".pre-rollback-" + hashlib.sha256(old).hexdigest() + ".bak")
        self.assertEqual(result["backup"], backup.name)
        self.assertEqual(backup.read_bytes(), old)
        self.assertEqual(legacy.read_bytes(), stale)
        self.assertEqual(output.read_bytes(), b"[00:01.00]one\n[00:02.50]two\n")
        status, again = self.rollback()
        self.assertEqual((status, again["unchanged"], again["backup"]), (200, True, None))
        self.assertEqual(sorted(p.name for p in output.parent.glob("*.bak")), sorted([backup.name, legacy.name]))
        status, check = self.rollback(check=True)
        self.assertTrue(check["unchanged"])

    def test_rollback_marks_every_line_pending_until_export_and_survives_reload(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, _output = self.report_for(audio, "song")
        self.serve(self.store())
        status, result = self.rollback()
        self.assertEqual(status, 200, result)
        marker = review_server._rereview_path(report)
        self.assertTrue(marker.is_file())
        self.assertIn(marker.name.casefold(), [Path(path).name.casefold() for path in review_server._song_files(self.store.cached_song(0))], "the watcher tracks its own marker as this song's sidecar")
        self.assertTrue(result["song"]["review_all_pending"])
        status, detail = self.call("GET", "/api/song/0")
        self.assertTrue(detail["review_all_pending"])
        self.assertEqual(len(detail["rows"]), result["lines"])
        self.store.reload()
        self.assertTrue(self.store.cached_song(0)["review_all_pending"], "server-side marker survives a report rebuild")
        current_id = str(self.store.cached_song(0)["report"])
        status, exported = self.call("POST", "/api/song/0/export", {"song_id": current_id, "audio": audio.name})
        self.assertEqual(status, 200, exported)
        self.assertFalse(marker.exists(), "successful export clears the re-review marker")
        self.assertFalse(self.call("GET", "/api/song/0")[1]["review_all_pending"])

    def test_rollback_marker_follows_audio_when_report_is_renamed(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, _output = self.report_for(audio, "song")
        self.serve(self.store())
        self.assertEqual(self.rollback()[0], 200)
        marker = review_server._rereview_path(report)
        renamed = report.with_name("regenerated.align-report.json")
        report.rename(renamed)
        restarted = review_server.ReviewStore(self.reports, [], checklist=self.checklist)
        self.assertTrue(restarted.songs[0]["review_all_pending"])
        self.assertTrue(review_server._rereview_path(renamed).is_file(), "the identity marker migrates beside the new report name")
        self.assertFalse(marker.exists())

    def test_rollback_sidecar_collision_preserves_stale_target(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, output = self.report_for(audio, "song")
        auto, edits = review_server.review_artifact_paths(report)
        auto_bytes = b"old auto baseline bytes"
        edits_bytes = b"old edits log bytes"
        auto.write_bytes(auto_bytes)
        edits.write_bytes(edits_bytes)
        legacy = auto.with_name(auto.name + ".pre-rollback-" + hashlib.sha256(auto_bytes).hexdigest()[:8] + ".bak")
        stale = b"stale sidecar backup bytes"
        legacy.write_bytes(stale)
        self.serve(self.store())
        status, result = self.rollback()
        self.assertEqual(status, 200, result)
        auto_backup = auto.with_name(auto.name + ".pre-rollback-" + hashlib.sha256(auto_bytes).hexdigest() + ".bak")
        edits_backup = edits.with_name(edits.name + ".pre-rollback-" + hashlib.sha256(edits_bytes).hexdigest()[:8] + ".bak")
        self.assertFalse(auto.exists() or edits.exists())
        self.assertEqual(auto_backup.read_bytes(), auto_bytes)
        self.assertEqual(edits_backup.read_bytes(), edits_bytes)
        self.assertEqual(legacy.read_bytes(), stale)
        self.assertEqual(result["parked"], [auto_backup.name, edits_backup.name])
        self.assertEqual(output.read_bytes(), b"[00:01.00]one\n[00:02.50]two\n")

    def test_rollback_failure_at_sidecar_move_restores_every_file(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, output = self.report_for(audio, "song", b"[00:01.00]old\n")
        auto, edits = review_server.review_artifact_paths(report)
        auto_bytes = b"old auto"
        edits_bytes = b"old edits"
        auto.write_bytes(auto_bytes)
        edits.write_bytes(edits_bytes)
        legacy = auto.with_name(auto.name + ".pre-rollback-" + hashlib.sha256(auto_bytes).hexdigest()[:8] + ".bak")
        stale = b"stale legacy sidecar backup"
        legacy.write_bytes(stale)
        before = {path: path.read_bytes() for path in (output, auto, edits, legacy)}
        auto_full_backup = auto.with_name(auto.name + ".pre-rollback-" + hashlib.sha256(auto_bytes).hexdigest() + ".bak")
        lrc_backup = output.with_name(output.name + ".pre-rollback-" + hashlib.sha256(before[output]).hexdigest() + ".bak")
        self.serve(self.store())
        original = review_server._park_sidecar
        calls = 0
        def fail_edits(path):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("injected sidecar move failure")
            return original(path)
        with mock.patch.object(review_server, "_park_sidecar", side_effect=fail_edits):
            status, result = self.rollback()
        self.assertEqual(status, 500)
        self.assertIn("nothing changed", result["error"])
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertEqual(legacy.read_bytes(), stale)
        self.assertFalse(auto_full_backup.exists(), "the newly created sidecar backup is consumed during compensation")
        self.assertFalse(lrc_backup.exists(), "the newly created LRC backup is removed during compensation")
        self.assertFalse(review_server._rereview_path(report).exists())
        self.assertFalse(list(output.parent.glob("*.stage")))
        self.assertFalse(list(report.parent.glob("*.stage")))

    def test_rollback_marker_write_failure_changes_nothing(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, output = self.report_for(audio, "song", b"[00:01.00]old\n")
        auto, edits = review_server.review_artifact_paths(report)
        auto.write_bytes(b"old auto")
        edits.write_bytes(b"old edits")
        before = {path: path.read_bytes() for path in (output, auto, edits)}
        self.serve(self.store())
        original = review_server._stage_bytes
        def fail_marker(path, data):
            if path.name.casefold().endswith(".review-rereview.json"):
                raise OSError("injected marker write failure")
            return original(path, data)
        with mock.patch.object(review_server, "_stage_bytes", side_effect=fail_marker):
            status, result = self.rollback()
        self.assertEqual(status, 500)
        self.assertIn("nothing changed", result["error"])
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertFalse(review_server._rereview_path(report).exists())
        self.assertFalse(list(output.parent.glob("*.stage")))

    def test_export_succeeds_when_marker_unlink_fails_and_rebuild_clears_stale_marker(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, _output = self.report_for(audio, "song")
        self.serve(self.store())
        self.assertEqual(self.rollback()[0], 200)
        marker = review_server._rereview_path(report)
        original = Path.unlink
        cleanup_attempts = 0
        def fail_marker(path, *args, **kwargs):
            nonlocal cleanup_attempts
            if path.name.casefold().endswith(".review-rereview.json"):
                cleanup_attempts += 1
                raise PermissionError("injected marker unlink failure")
            return original(path, *args, **kwargs)
        with mock.patch.object(Path, "unlink", fail_marker):
            status, result = self.call("POST", "/api/song/0/export", {"song_id": self.store.cached_song(0)["report"], "audio": audio.name})
        self.assertEqual(status, 200, result)
        self.assertGreaterEqual(cleanup_attempts, 3, "marker cleanup made its bounded retries")
        self.assertTrue(marker.exists(), "the failed cleanup leaves the marker for the next rebuild")
        self.store.reload()
        self.assertFalse(marker.exists(), "the export timestamp makes the marker stale")
        self.assertFalse(self.store.songs[0]["review_all_pending"])

    def test_review_sidecars_are_parked_not_deleted(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        report, output = self.report_for(audio, "song", b"[00:01.00]one\n[00:02.50]two\n")
        auto, edits = review_server.review_artifact_paths(report)
        auto.write_bytes(b"[00:01.00]one\n[00:02.50]two\n")
        edits.write_text("{}", encoding="utf-8")
        decisions = report.with_name("song.review-decisions.jsonl")
        decisions.write_text("{}\n", encoding="utf-8")
        self.serve(self.store())
        status, result = self.rollback()
        self.assertEqual(status, 200, result)
        self.assertFalse(auto.exists() or edits.exists())
        self.assertEqual(len(result["parked"]), 2)
        self.assertTrue(all((report.parent / name).is_file() for name in result["parked"]))
        self.assertTrue(decisions.exists(), "the append-only decision log stays")

    def test_nothing_is_written_without_embedded_synced_lyrics(self) -> None:
        plain = self.flac("A", "plain", None)
        unsynced = self.flac("A", "unsynced", "just words\r\nno times")
        keep = b"[00:01.00]keep\n"
        _r1, out1 = self.report_for(plain, "plain", keep)
        _r2, out2 = self.report_for(unsynced, "unsynced")
        self.serve(self.store())
        for index, name in ((0, "plain"), (1, "unsynced")):
            self.assertEqual(self.store.songs[index]["song"], name)
        status, result = self.rollback(0)
        self.assertEqual((status, result["code"]), (422, "no_embedded_lyrics"))
        status, result = self.rollback(1)
        self.assertEqual((status, result["code"]), (422, "embedded_not_synced"))
        self.assertEqual(out1.read_bytes(), keep)
        self.assertFalse(out2.exists())
        self.assertEqual(list(out1.parent.glob("*.bak")), [])

    def test_same_auth_rules_as_save(self) -> None:
        audio = self.flac("A", "song", LRC_TEXT)
        _report, output = self.report_for(audio, "song")
        self.serve(self.store())
        song_id = str(self.store.songs[0]["report"])
        self.assertEqual(self.call("POST", "/api/song/0/rollback", {"song_id": song_id}, {"X-Review-Token": None})[0], 403)
        self.assertEqual(self.call("POST", "/api/song/0/rollback", {"song_id": song_id}, {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.call("POST", "/api/song/0/rollback", {})[0], 409, "a write names its song")
        self.assertEqual(self.call("POST", "/api/song/0/rollback", {"song_id": "other"})[0], 409)
        self.assertFalse(output.exists())
        self.store.read_only = True
        self.assertEqual(self.call("POST", "/api/song/0/rollback", {"song_id": song_id})[0], 403)
        self.assertFalse(output.exists())

    def test_checklist_hidden_song_is_found_and_listed_by_a_rollback(self) -> None:
        shown = self.flac("A", "shown", LRC_TEXT)
        done = self.flac("B", "done song", LRC_TEXT)
        self.report_for(shown, "shown", b"[00:01.00]x\n")
        _r, output = self.report_for(done, "done song")
        self.write_checklist(tc.row(1, "未審", "shown", "A"), tc.row(2, "PASS", "done song", "B"))
        self.serve(self.store())
        self.assertEqual([song["song"] for song in self.store.songs], ["shown"])
        self.assertEqual(self.call("GET", "/api/find?q=", headers={"X-Review-Token": None})[0], 403)
        status, found = self.call("GET", "/api/find?q=")
        self.assertEqual([(item["song"], item["hidden"]) for item in found["songs"]], [("done song", True)], "an empty query lists the hidden songs")
        status, found = self.call("GET", "/api/find?q=SHOWN")
        self.assertEqual([(item["song"], item["hidden"]) for item in found["songs"]], [("shown", False)])
        hidden = self.call("GET", "/api/find?q=done")[1]["songs"][0]
        self.assertGreaterEqual(hidden["index"], review_server.HIDDEN_INDEX_BASE)
        status, result = self.call("POST", f"/api/song/{hidden['index']}/rollback", {"song_id": hidden["report"]})
        self.assertEqual(status, 200, result)
        self.assertLess(result["index"], review_server.HIDDEN_INDEX_BASE)
        self.assertEqual(output.read_bytes(), b"[00:01.00]one\n[00:02.50]two\n")
        self.assertEqual(sorted(song["song"] for song in self.store.songs), ["done song", "shown"])
        listed = self.call("GET", "/api/songs")[1]
        self.assertEqual(len(listed), 2)
        self.store.reload()   # a rebuild keeps it: pinned for the server's lifetime
        self.assertEqual(sorted(song["song"] for song in self.store.songs), ["done song", "shown"])
        self.assertEqual(self.store.hidden_count(), 0)
        restarted = review_server.ReviewStore(self.reports, [], checklist=self.checklist)
        self.assertEqual(sorted(song["song"] for song in restarted.songs), ["done song", "shown"], "marker is a persisted checklist pin")
        self.assertTrue(next(song for song in restarted.songs if song["song"] == "done song")["review_all_pending"])


if __name__ == "__main__":
    unittest.main()
