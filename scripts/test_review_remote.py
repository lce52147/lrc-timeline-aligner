from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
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

import qr_encoder
import review_remote
import review_server

REMOTE = "pc.test.ts.net:8446"
REMOTE_ORIGIN = "https://pc.test.ts.net:8446"
PROXY = {"X-Forwarded-For": "100.99.211.103", "X-Forwarded-Host": REMOTE, "X-Forwarded-Proto": "https", "Tailscale-User-Login": "me@example.com"}


class HostParsingTests(unittest.TestCase):
    def test_names_ports_and_default_port(self) -> None:
        hosts = review_remote.parse_remote_hosts(["PC.test.ts.net:8446"], env_value="other.ts.net, third.ts.net:443")
        self.assertEqual(hosts["pc.test.ts.net:8446"], "https://pc.test.ts.net:8446")
        self.assertEqual(hosts["other.ts.net"], "https://other.ts.net")
        self.assertEqual(hosts["other.ts.net:443"], "https://other.ts.net")
        self.assertEqual(hosts["third.ts.net"], "https://third.ts.net")
        self.assertEqual(review_remote.parse_remote_hosts([], env_value=""), {})

    def test_environment_variable_is_read_when_no_override(self) -> None:
        with mock.patch.dict(os.environ, {review_remote.ENV_HOSTS: "env.ts.net:8446"}):
            self.assertEqual(list(review_remote.parse_remote_hosts()), ["env.ts.net:8446"])

    def test_unusable_entries_are_refused(self) -> None:
        for bad in ("127.0.0.1", "127.0.0.1:58400", "localhost", "a.localhost", "10.0.0.5:8446", "bad host", "x.ts.net:0", "x.ts.net:99999", "-x.ts.net", "https://x.ts.net"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review_remote.parse_remote_hosts([bad], env_value="")

    def test_remote_token_is_persistent_and_rotates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "token.txt"
            first = review_remote.load_remote_token(path)
            self.assertGreaterEqual(len(first), 43)
            self.assertEqual(review_remote.load_remote_token(path), first)
            self.assertEqual(path.read_text(encoding="ascii").strip(), first)
            rotated = review_remote.load_remote_token(path, rotate=True)
            self.assertNotEqual(rotated, first)
            self.assertEqual(review_remote.load_remote_token(path), rotated)
            path.write_text("short", encoding="ascii")  # a damaged file is replaced, never trusted
            self.assertGreaterEqual(len(review_remote.load_remote_token(path)), 43)

    def test_token_file_is_ignored_by_git_and_outside_tracked_tree(self) -> None:
        root = SCRIPTS.parent
        if not (root / ".git").exists():
            self.skipTest("not a git checkout")
        result = subprocess.run(["git", "check-ignore", "-q", "outputs/review_remote_token.txt"], cwd=root, capture_output=True, creationflags=0x08000000 if os.name == "nt" else 0)
        self.assertEqual(result.returncode, 0, "outputs/review_remote_token.txt must be git-ignored")


class MatchSongTests(unittest.TestCase):
    SONGS = [
        {"song": "one", "audio_path": r"D:\Music\Album\01 Ｓong.flac", "duration_seconds": 200.0},
        {"song": "two", "audio_path": "/m/Title.m4a", "duration_seconds": 100.0},
        {"song": "three", "audio_path": "/m/other/Title.flac", "duration_seconds": 101.0},
        {"song": "four", "audio_path": "/m/Tagged.flac", "duration_seconds": 180.0},
        {"song": "five", "audio_path": "/m/Tagged2.flac", "duration_seconds": 250.0},
    ]
    TAGS = {"/m/Tagged.flac": ("Hello World", "Some Artist"), "/m/Tagged2.flac": ("Hello World", "Some Artist")}

    def tags(self, path):
        return self.TAGS.get(path.replace("\\", "/"), ("", ""))

    def test_stem_match_is_case_folded_nfc_and_ignores_directory_and_extension(self) -> None:
        for name in ("01 ｓong.FLAC", r"C:\x\01 Ｓong.flac", "/sdcard/Music/01 Ｓong.mp3", "01 Ｓong"):
            with self.subTest(name=name):
                self.assertEqual(review_remote.match_song(self.SONGS, file=name, tags=self.tags), (0, None))
        composed, decomposed = "\u00e9", "e\u0301"
        songs = [{"song": "x", "audio_path": f"/m/caf{composed}.flac", "duration_seconds": 1}]
        self.assertEqual(review_remote.match_song(songs, file=f"CAF{decomposed}.flac", tags=self.tags), (0, None))

    def test_a_shared_stem_is_ambiguous(self) -> None:
        index, candidates = review_remote.match_song(self.SONGS, file="Title.flac", tags=self.tags)
        self.assertIsNone(index)
        self.assertEqual([item["index"] for item in candidates], [1, 2])

    def test_title_and_artist_need_the_duration_within_two_seconds(self) -> None:
        self.assertEqual(review_remote.match_song(self.SONGS, file="unknown.flac", title="hello world", artist="SOME ARTIST", duration_ms=180900, tags=self.tags), (3, None))
        self.assertEqual(review_remote.match_song(self.SONGS, file="unknown.flac", title="Hello World", artist="Some Artist", duration_ms=250000, tags=self.tags), (4, None))
        self.assertEqual(review_remote.match_song(self.SONGS, title="Hello World", artist="Some Artist", duration_ms=183100, tags=self.tags), (None, []))
        both = review_remote.match_song(self.SONGS, title="Hello World", artist="Some Artist", tags=self.tags)  # no duration: both songs fit
        self.assertEqual((both[0], [item["index"] for item in both[1]]), (None, [3, 4]))

    def test_no_match(self) -> None:
        self.assertEqual(review_remote.match_song(self.SONGS, file="nothing.flac", title="a", artist="b", duration_ms=1, tags=self.tags), (None, []))
        self.assertEqual(review_remote.match_song(self.SONGS, tags=self.tags), (None, []))


class QrTests(unittest.TestCase):
    CAPACITY = {1: (19, 16, 13, 9), 2: (34, 28, 22, 16), 3: (55, 44, 34, 26), 4: (80, 64, 48, 36), 5: (108, 86, 62, 46),
                6: (136, 108, 76, 60), 7: (156, 124, 88, 66), 8: (194, 154, 110, 86), 9: (232, 182, 132, 100), 10: (274, 216, 154, 122)}

    def test_data_capacity_table_matches_the_standard(self) -> None:
        for version, values in self.CAPACITY.items():
            for level, expected in zip("LMQH", values):
                self.assertEqual(qr_encoder.data_capacity(version, level), expected, (version, level))

    @staticmethod
    def _read_back(cells):
        """A minimal reader: format info -> mask, unmask, zig-zag codewords, de-interleave, Reed-Solomon check, byte-mode payload."""
        size = len(cells)
        version = (size - 17) // 4
        bits = 0
        for i in range(0, 6):
            bits |= cells[i][8] << i
        bits |= cells[7][8] << 6 | cells[8][8] << 7 | cells[8][7] << 8
        for i in range(9, 15):
            bits |= cells[8][14 - i] << i
        valid = {}
        for ecc_bits in range(4):
            for mask in range(8):
                data = ecc_bits << 3 | mask
                rem = data
                for _ in range(10):
                    rem = (rem << 1) ^ ((rem >> 9) * 0x537)
                valid[((data << 10) | rem) ^ 0x5412] = (ecc_bits, mask)
        ecc_bits, mask = valid[bits]
        level = {1: "L", 0: "M", 3: "Q", 2: "H"}[ecc_bits]
        matrix = qr_encoder._Matrix(version)
        matrix.draw_functions()
        matrix.cells = [list(row) for row in cells]
        matrix.apply_mask(mask)
        stream, index = [], 0
        for right in range(size - 1, 0, -2):
            if right <= 6:
                right -= 1
            for vert in range(size):
                for j in range(2):
                    x, y = right - j, (size - 1 - vert) if ((right + 1) & 2) == 0 else vert
                    if not matrix.reserved[y][x]:
                        stream.append(int(matrix.cells[y][x]))
        words = [int("".join(map(str, stream[i:i + 8])), 2) for i in range(0, len(stream) - 7, 8)]
        row = qr_encoder._ECL_ROW[level]
        blocks, ecc_len, raw = qr_encoder._BLOCKS[row][version], qr_encoder._ECC_PER_BLOCK[row][version], qr_encoder._raw_codewords(version)
        short, short_len = blocks - raw % blocks, raw // blocks
        lengths = [short_len + (0 if i < short else 1) for i in range(blocks)]
        parts = [[] for _ in range(blocks)]
        pos = 0
        # data columns first, then ecc columns (the standard order)
        data_len = [lengths[j] - ecc_len for j in range(blocks)]
        for i in range(max(data_len)):
            for j in range(blocks):
                if i < data_len[j]:
                    parts[j].append(words[pos])
                    pos += 1
        for i in range(ecc_len):
            for j in range(blocks):
                parts[j].append(words[pos])
                pos += 1
        divisor = qr_encoder._rs_divisor(ecc_len)
        data = []
        for j in range(blocks):
            body, parity = parts[j][:data_len[j]], parts[j][data_len[j]:]
            assert qr_encoder._rs_remainder(body, divisor) == parity, "Reed-Solomon check failed"
            data += body
        bit_text = "".join(f"{byte:08b}" for byte in data)
        assert bit_text[:4] == "0100"
        count_bits = 8 if version < 10 else 16
        count = int(bit_text[4:4 + count_bits], 2)
        payload = bytes(int(bit_text[4 + count_bits + 8 * i:4 + count_bits + 8 * i + 8], 2) for i in range(count))
        return payload.decode("utf-8"), version, level

    def test_matrices_read_back_for_every_level_and_version(self) -> None:
        for level in "LMQH":
            for version in range(1, 11):
                capacity = qr_encoder.data_capacity(version, level) - (2 if version < 10 else 3)
                for length in (capacity, max(1, capacity - 5)):
                    text = ("lrc/é漢-" * 60)[:length]
                    while len(text.encode()) > capacity:
                        text = text[:-1]
                    with self.subTest(level=level, version=version, length=length):
                        got, read_version, read_level = self._read_back(qr_encoder.encode(text, level))
                        self.assertEqual((got, read_level), (text, level))
                        self.assertLessEqual(read_version, version)

    def test_pairing_sized_text_and_function_patterns(self) -> None:
        text = "https://pc.test.ts.net:8446/#t=" + "A" * 43
        cells = qr_encoder.encode(text)
        self.assertEqual(self._read_back(cells)[0], text)
        size = len(cells)
        for x0, y0 in ((0, 0), (size - 7, 0), (0, size - 7)):  # finder patterns
            for dy in range(7):
                for dx in range(7):
                    ring = max(abs(dx - 3), abs(dy - 3))
                    self.assertEqual(cells[y0 + dy][x0 + dx], ring != 2, (x0, y0, dx, dy))
        self.assertTrue(cells[size - 8][8])  # the fixed dark module

    def test_svg_is_standalone_and_too_long_text_is_refused(self) -> None:
        markup = qr_encoder.svg("chtholly://pair?url=https%3A%2F%2Fpc.test.ts.net%3A8446&t=" + "B" * 43)
        self.assertTrue(markup.startswith("<svg ") and markup.endswith("</svg>"))
        self.assertNotIn("http://", markup.replace("http://www.w3.org/2000/svg", ""))
        self.assertEqual(markup, qr_encoder.svg("chtholly://pair?url=https%3A%2F%2Fpc.test.ts.net%3A8446&t=" + "B" * 43))
        with self.assertRaises(ValueError):
            qr_encoder.svg("x" * 400)


class RemoteServerBase(unittest.TestCase):
    remote_on = True

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"LRC_EXPORT_ARCHIVE_DIR": "off"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.token_file = self.root / "remote-token.txt"
        patcher = mock.patch.dict(os.environ, {review_remote.ENV_TOKEN_FILE: str(self.token_file)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.output = self.root / "Song One.lrc"
        self.audio = self.root / "Song One.flac"
        self.stem = self.root / "Song One-stem.wav"
        lines = [b"[ar:test]", b"[00:00.00]title", b"[00:01.00]one", b"[00:02.00]two", b"[00:03.00]three", b"[00:04.00]four", b""]
        self.original = b"\xef\xbb\xbf" + b"\n".join(lines)
        self.output.write_bytes(self.original)
        self.audio.write_bytes(b"0123456789")
        self.stem.write_bytes(b"stem-audio")
        assignments = [{"entry": n, "lrc_tag": f"[00:0{n}.00]", "review_required": True, "verification_status": "review-required",
                        "candidates": [{"time": n + 0.4, "source": "ctc", "score": .9}]} for n in range(1, 5)]
        self.report = self.root / "Song One.align-report.json"
        self.report.write_text(json.dumps({"audio_path": str(self.audio), "ctc_audio_path": str(self.stem), "output_path": str(self.output),
                                           "display_lines": 5, "timing_entries": 4, "duration_seconds": 100.0,
                                           "published_lrc_sha256": hashlib.sha256(self.original).hexdigest(), "assignments": assignments}), encoding="utf-8")
        self.store = review_server.ReviewStore(self.root, [self.report])
        self.server = review_server.http.server.ThreadingHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        self.server.store = self.store
        self.server.token = "local-token"
        if self.remote_on:
            self.server.remote_hosts = review_remote.parse_remote_hosts([REMOTE], env_value="")
            self.server.remote_token = review_remote.load_remote_token()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)
        self.local = f"127.0.0.1:{self.server.server_port}"

    def _stop(self) -> None:
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()

    def request(self, method, path, host=None, token=None, origin=None, body=None, headers=None):
        merged = {"Host": host or self.local}
        if token is not None:
            merged["X-Review-Token"] = token
        if origin is not None:
            merged["Origin"] = origin
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            merged["Content-Type"] = "application/json"
        merged.update(headers or {})
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request(method, path, body=data, headers=merged)
        response = connection.getresponse()
        payload = response.read()
        result = response.status, dict(response.getheaders()), payload
        connection.close()
        return result

    def as_remote(self, method, path, body=None, token=None, origin=REMOTE_ORIGIN, headers=None):
        return self.request(method, path, host=REMOTE, token=self.server.remote_token if token is None else token, origin=origin if method == "POST" else None,
                            body=body, headers={**PROXY, **(headers or {})})

    def as_local(self, method, path, body=None, token="local-token", origin="auto", headers=None):
        if origin == "auto":
            origin = f"http://{self.local}" if method == "POST" else None
        return self.request(method, path, token=token, origin=origin, body=body, headers=headers)

    def detail(self):
        return json.loads(self.as_local("GET", "/api/song/0")[2])

    def flag_body(self, flag_id="flag-0001-aaaa", row=0, **extra):
        detail = self.detail()
        base = {"song_id": detail["report"], "flag_id": flag_id, "line_key": detail["rows"][row]["line_key"], "entry": detail["rows"][row]["entry"], "position_s": 1.25,
                "lrc_sha256": detail["base_sha256"], "device": "XQ-FS72"}
        return {**base, **extra}

    def flag_file(self):
        return self.root / "Song One.review-flags.jsonl"


class AccessMatrixTests(RemoteServerBase):
    def test_token_matrix_on_every_read(self) -> None:
        remote = self.server.remote_token
        self.assertEqual(self.as_local("GET", "/api/songs")[0], 200)
        self.assertEqual(self.as_remote("GET", "/api/songs")[0], 200)
        self.assertEqual(self.as_remote("GET", "/api/songs", token="local-token")[0], 403, "the local token must not work on the remote host")
        self.assertEqual(self.as_local("GET", "/api/songs", token=remote)[0], 403, "the remote token must not work on the local host")
        self.assertEqual(self.as_remote("GET", "/api/songs", token="")[0], 403)
        self.assertEqual(self.as_local("GET", "/api/songs", token=None)[0], 403)

    def test_unknown_and_spoofed_hosts(self) -> None:
        for host in ("evil.example", "pc.test.ts.net", "pc.test.ts.net:9999", "127.0.0.1:1", "localhost:%d" % self.server.server_port):
            with self.subTest(host=host):
                self.assertEqual(self.request("GET", "/api/songs", host=host, token="local-token")[0], 403)
                self.assertEqual(self.request("GET", "/", host=host)[0], 403)
        # a client that reached us through the proxy and says Host: 127.0.0.1 is not the local page
        self.assertEqual(self.request("GET", "/api/songs", token="local-token", headers=PROXY)[0], 403)
        self.assertEqual(self.request("GET", "/api/songs", token="local-token", headers={"X-Forwarded-For": "1.2.3.4"})[0], 403)
        self.assertEqual(self.request("GET", "/", headers={"Tailscale-User-Login": "x@y"})[0], 403)

    def test_host_header_is_case_insensitive_for_the_allowlist(self) -> None:
        status, _h, _d = self.request("GET", "/api/songs", host=REMOTE.upper(), token=self.server.remote_token, headers=PROXY)
        self.assertEqual(status, 200)

    def test_audio_and_peaks_use_the_token_of_their_host(self) -> None:
        remote = self.server.remote_token
        status, headers, data = self.request("GET", f"/audio/0/flac?t={remote}", host=REMOTE, headers={**PROXY, "Range": "bytes=2-5"})
        self.assertEqual((status, data, headers["Content-Range"]), (206, b"2345", "bytes 2-5/10"))
        self.assertEqual(self.request("GET", "/audio/0/flac?t=local-token", host=REMOTE, headers=PROXY)[0], 403)
        self.assertEqual(self.request("GET", f"/audio/0/flac?t={remote}")[0], 403)
        self.assertEqual(self.request("GET", "/audio/0/flac?t=local-token", headers={"Range": "bytes=0-1"})[0], 206)
        self.assertEqual(self.request("HEAD", f"/audio/0/flac?t={remote}", host=REMOTE, headers=PROXY)[0], 200)

    def test_post_origin_matrix(self) -> None:
        body = {"entry": 1, "decision": "keep"}
        path = "/api/song/0/decision"
        self.assertEqual(self.as_remote("POST", path, body)[0], 200)
        self.assertEqual(self.as_remote("POST", path, body, origin="https://evil.example")[0], 403)
        self.assertEqual(self.as_remote("POST", path, body, origin=f"http://{self.local}")[0], 403, "the local origin is not valid on the remote host")
        self.assertEqual(self.as_remote("POST", path, body, origin="http://pc.test.ts.net:8446")[0], 403, "http scheme is refused")
        self.assertEqual(self.as_remote("POST", path, body, origin=None)[0], 403, "a decision needs an Origin")
        self.assertEqual(self.as_remote("POST", path, body, token="local-token")[0], 403)
        self.assertEqual(self.as_local("POST", path, body)[0], 200)
        self.assertEqual(self.as_local("POST", path, body, origin=REMOTE_ORIGIN)[0], 403, "the remote origin is not valid on the local host")
        self.assertEqual(self.as_local("POST", path, body, origin=None)[0], 403)
        self.assertEqual(self.as_local("POST", path, body, token=self.server.remote_token)[0], 403)

    def test_remote_save_and_stale_save(self) -> None:
        detail = self.detail()
        edits = [{"entry": 1, "cs": 150, "source": "manual", "nudge_cs": 10, "line_key": detail["rows"][0]["line_key"]}]
        status, _h, data = self.as_remote("POST", "/api/song/0/save", {"base_sha256": detail["base_sha256"], "edits": edits})
        self.assertEqual(status, 200, data)
        self.assertIn(b"[00:01.50]one", self.output.read_bytes())
        status, _h, data = self.as_local("POST", "/api/song/0/save", {"base_sha256": detail["base_sha256"], "edits": edits})
        self.assertEqual(status, 409, "a save with the old base is stale")
        self.assertIn(b"[00:01.50]one", self.output.read_bytes())

    def test_admin_and_import_endpoints_are_not_reachable_remotely(self) -> None:
        self.server.hot = mock.MagicMock()
        self.server.jobs = mock.MagicMock()
        self.addCleanup(setattr, self.server, "hot", None)
        for method, path, body in (("GET", "/api/admin/version", None), ("POST", "/api/admin/hot-update", None), ("POST", "/api/admin/shutdown", None),
                                   ("POST", "/api/pick", {"kind": "audio"}), ("POST", "/api/import/inspect", {"paths": ["x"]}),
                                   ("POST", "/api/import/lyrics", {"audio": "x", "text": "y"}), ("POST", "/api/jobs", {"items": []}),
                                   ("POST", "/api/jobs/abc/cancel", {}), ("POST", "/api/remote/reset-token", {})):
            with self.subTest(path=path):
                self.assertEqual(self.as_remote(method, path, body)[0], 403)
                self.assertEqual(self.as_remote(method, path, body, headers={"Origin": REMOTE_ORIGIN})[0], 403)
        self.server.jobs.enqueue.assert_not_called()
        self.assertFalse(self.server.hot.request.called)
        self.assertEqual(self.as_remote("GET", "/api/remote/pairing")[0], 403)
        status, _h, data = self.as_remote("GET", "/api/jobs")
        self.assertEqual((status, json.loads(data)), (200, {"import_enabled": False, "jobs": []}))

    def test_a_refused_post_drains_its_body_and_closes_the_connection(self) -> None:
        big = b'{"pad": "' + b"x" * 200000 + b'"}'
        cases = (("/api/admin/shutdown", REMOTE, self.server.remote_token, PROXY), ("/api/pick", REMOTE, self.server.remote_token, PROXY),
                 ("/api/song/0/save", "evil.example", self.server.remote_token, {}), ("/api/song/0/save", REMOTE, "wrong-token", PROXY),
                 ("/api/song/0/save", self.local, "wrong-token", {}))
        for round_ in range(12):
            for path, host, token, extra in cases:
                with self.subTest(path=path, host=host, round=round_):
                    connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
                    connection.request("POST", path, body=big, headers={"Host": host, "X-Review-Token": token, "Origin": REMOTE_ORIGIN, "Content-Type": "application/json", **extra})
                    response = connection.getresponse()
                    response.read()
                    self.assertEqual(response.status, 403)
                    self.assertEqual((response.getheader("Connection") or "").lower(), "close")
                    connection.close()

    def test_a_local_post_the_handler_never_reads_is_drained_too(self) -> None:
        self.server.hot = mock.MagicMock()
        self.addCleanup(setattr, self.server, "hot", None)
        for _ in range(12):
            connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
            connection.request("POST", "/api/admin/shutdown", body=b"x" * 100000, headers={"Host": self.local, "X-Review-Token": "wrong", "Content-Type": "application/json"})
            response = connection.getresponse()
            response.read()
            self.assertEqual(response.status, 403)
            connection.close()

    def test_local_admin_still_works_with_the_local_header_set(self) -> None:
        self.server.hot = mock.MagicMock()
        self.server.hot.info.return_value = {"x": 1}
        self.addCleanup(setattr, self.server, "hot", None)
        status, _h, data = self.request("GET", "/api/admin/version")
        self.assertEqual((status, json.loads(data)), (200, {"x": 1}))
        self.assertEqual(self.request("GET", "/api/admin/version", headers=PROXY)[0], 403)

    def test_enabling_remote_does_not_change_local_responses(self) -> None:
        plain = review_server.http.server.ThreadingHTTPServer(("127.0.0.1", 0), review_server.ReviewHandler)
        plain.store, plain.token = self.store, "local-token"
        thread = threading.Thread(target=plain.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (plain.shutdown(), thread.join(timeout=3), plain.server_close()))
        def fetch(server, path, token="local-token"):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            connection.request("GET", path, headers={"Host": f"127.0.0.1:{server.server_port}", "X-Review-Token": token})
            response = connection.getresponse()
            data = response.read()
            connection.close()
            return response.status, data.replace(str(server.server_port).encode(), b"PORT")
        for path in ("/api/songs", "/api/song/0", "/api/song/9", "/api/excluded", "/nope"):
            with self.subTest(path=path):
                self.assertEqual(fetch(self.server, path), fetch(plain, path))
        self.assertEqual(fetch(self.server, "/api/songs", "bad"), fetch(plain, "/api/songs", "bad"))


class RemoteOffTests(RemoteServerBase):
    remote_on = False

    def test_default_off_refuses_remote_hosts_and_creates_no_token(self) -> None:
        self.assertEqual(self.request("GET", "/api/songs", host=REMOTE, token="x", headers=PROXY)[0], 403)
        self.assertEqual(self.request("GET", "/api/songs", host=REMOTE, token="")[0], 403)
        self.assertFalse(self.token_file.exists())
        self.assertEqual(self.as_local("GET", "/api/songs")[0], 200)
        # without proxy marks today's local behaviour is untouched
        self.assertEqual(self.request("GET", "/api/songs", token="local-token")[0], 200)

    def test_proxied_request_with_a_local_host_is_refused_when_remote_is_off(self) -> None:
        # a tailnet client behind a still-present serve entry forges Host: 127.0.0.1:<port>; the proxy marks make it non-local
        marks = ({"X-Forwarded-For": "100.99.211.103"}, {"X-Forwarded-Host": REMOTE}, {"Forwarded": "for=1.2.3.4"}, {"Tailscale-User-Login": "me@example.com"}, PROXY)
        body = self.flag_body("flag-off-0001")
        self.server.hot = mock.MagicMock()
        self.server.hot.info.return_value = {"x": 1}
        calls = (("GET", "/api/admin/version", None), ("POST", "/api/admin/hot-update", None), ("POST", "/api/admin/shutdown", None), ("GET", "/api/songs", None),
                 ("GET", "/api/song/0", None), ("POST", "/api/song/0/save", {"base_sha256": "0" * 64, "edits": []}), ("POST", "/api/song/0/flag", body),
                 ("GET", "/api/remote/lookup?file=Song%20One.flac", None))
        for headers in marks:
            for method, path, payload in calls:
                with self.subTest(headers=sorted(headers), path=path):
                    origin = f"http://{self.local}" if method == "POST" else None
                    self.assertEqual(self.request(method, path, token="local-token", origin=origin, body=payload, headers=headers)[0], 403)
        self.assertFalse(self.flag_file().exists())
        self.assertFalse(self.server.hot.request.called)
        self.assertEqual(self.as_local("GET", "/api/admin/version")[0], 200)  # no proxy marks: unchanged

    def test_pairing_reports_off_and_reset_is_refused(self) -> None:
        status, _h, data = self.as_local("GET", "/api/remote/pairing")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(data)["enabled"])
        self.assertEqual(self.as_local("POST", "/api/remote/reset-token", {})[0], 409)
        self.assertFalse(self.token_file.exists())

    def test_empty_remote_token_never_authenticates(self) -> None:
        self.server.remote_hosts = review_remote.parse_remote_hosts([REMOTE], env_value="")
        self.server.remote_token = ""
        self.assertEqual(self.request("GET", "/api/songs", host=REMOTE, token="", headers=PROXY)[0], 403)


class PairingTests(RemoteServerBase):
    def test_local_pairing_panel_data(self) -> None:
        status, _h, data = self.as_local("GET", "/api/remote/pairing")
        info = json.loads(data)
        self.assertEqual(status, 200)
        token = self.server.remote_token
        self.assertEqual(info["base_url"], REMOTE_ORIGIN)
        self.assertEqual(info["url"], f"{REMOTE_ORIGIN}/#t={token}")
        self.assertEqual(info["app_link"], f"chtholly://pair?url=https%3A%2F%2Fpc.test.ts.net%3A8446&t={token}")
        self.assertTrue(info["qr_url_svg"].startswith("<svg") and info["qr_app_svg"].startswith("<svg"))
        self.assertNotEqual(info["qr_url_svg"], info["qr_app_svg"])
        self.assertEqual(self.as_local("GET", "/api/remote/pairing", token="nope")[0], 403)
        self.assertEqual(self.as_local("GET", "/api/remote/pairing", token=token)[0], 403)

    def test_the_remote_token_never_reaches_a_remote_response(self) -> None:
        token = self.server.remote_token
        self.assertNotIn(token.encode(), self.as_remote("GET", "/api/songs")[2] + self.as_remote("GET", "/api/song/0")[2] + self.as_remote("GET", "/api/status")[2]
                         + self.as_remote("GET", "/api/version")[2] + self.request("GET", "/", host=REMOTE, headers=PROXY)[2])

    def test_reset_rotates_the_token_at_once(self) -> None:
        old = self.server.remote_token
        status, _h, data = self.as_local("POST", "/api/remote/reset-token", {})
        self.assertEqual(status, 200)
        new = json.loads(data)["url"].split("#t=")[1]
        self.assertNotEqual(new, old)
        self.assertEqual(self.token_file.read_text(encoding="ascii").strip(), new)
        self.assertEqual(self.as_remote("GET", "/api/songs", token=old)[0], 403)
        self.assertEqual(self.as_remote("GET", "/api/songs", token=new)[0], 200)
        self.assertEqual(self.as_local("POST", "/api/remote/reset-token", {}, origin="https://evil.example")[0], 403)
        self.assertEqual(self.as_local("POST", "/api/remote/reset-token", {}, token="bad")[0], 403)


class LookupTests(RemoteServerBase):
    def lookup(self, query, remote=True, **headers):
        query = query.replace(" ", "%20")
        if remote:
            return self.request("GET", "/api/remote/lookup?" + query, host=REMOTE, token=self.server.remote_token, headers={**PROXY, **headers})
        return self.request("GET", "/api/remote/lookup?" + query, token="local-token", headers=headers)

    def test_lookup_by_file_name_returns_text_entries_and_etag(self) -> None:
        status, headers, data = self.lookup("file=song%20ONE.flac")
        self.assertEqual(status, 200)
        payload = json.loads(data)
        detail = self.detail()
        self.assertEqual((payload["index"], payload["song"], payload["lrc_sha256"]), (0, "Song One", detail["base_sha256"]))
        self.assertRegex(headers["ETag"], r'^"%s-0-[0-9a-f]{12}-f0"$' % detail["base_sha256"])
        self.assertIn("[00:01.00]one", payload["lrc_text"])
        self.assertFalse(payload["lrc_text"].startswith("\ufeff"))
        self.assertEqual([item["entry"] for item in payload["entries"]], [1, 2, 3, 4])
        self.assertEqual(payload["entries"][0], {"entry": 1, "line_key": detail["rows"][0]["line_key"], "cs": 100, "lines": ["one"]})
        self.assertFalse(payload["has_flags"])
        self.assertEqual(json.loads(self.lookup("file=Song One.flac", remote=False)[2])["lrc_sha256"], payload["lrc_sha256"])

    def test_if_none_match_gives_304_until_the_lrc_changes(self) -> None:
        _s, first, body = self.lookup("file=Song One.flac")
        sha, tag = json.loads(body)["lrc_sha256"], first["ETag"].strip('"')
        for value in (tag, f'"{tag}"', f'W/"{tag}"'):
            with self.subTest(value=value):
                status, headers, data = self.lookup("file=Song One.flac", **{"If-None-Match": value})
                self.assertEqual((status, data), (304, b""))
                self.assertEqual(headers["ETag"], f'"{tag}"')
        self.assertEqual(self.lookup("file=Song One.flac", **{"If-None-Match": f'"{sha}"'})[0], 200, "the bare LRC sha is not the validator any more")
        self.output.write_bytes(self.original.replace(b"one", b"uno"))
        status, _h, data = self.lookup("file=Song One.flac", **{"If-None-Match": tag})
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(data)["lrc_sha256"], sha)

    def test_etag_changes_when_the_flag_state_changes(self) -> None:
        _s, headers, data = self.lookup("file=Song One.flac")
        first, etag = json.loads(data), headers["ETag"]
        self.assertFalse(first["has_flags"])
        landed = self.request("POST", f"/api/song/{first['index']}/flag", host=REMOTE, token=self.server.remote_token, body={**self.flag_body("flag-etag-0002"), "song_id": first["song_id"], "lrc_sha256": first["lrc_sha256"]}, headers=PROXY)
        self.assertEqual(landed[0], 200)
        status, headers2, data2 = self.lookup("file=Song One.flac", **{"If-None-Match": etag})
        self.assertEqual(status, 200, "a new flag state must not be answered with 304")
        self.assertTrue(json.loads(data2)["has_flags"])
        self.assertNotEqual(headers2["ETag"], etag)
        self.assertEqual(self.lookup("file=Song One.flac", **{"If-None-Match": headers2["ETag"]})[0], 304)

    def test_a_caching_client_gets_the_new_index_after_a_resort(self) -> None:
        status, headers, data = self.lookup("file=Song One.flac")
        first = json.loads(data)
        etag = headers["ETag"]
        body = {**self.flag_body("flag-etag-0001"), "song_id": first["song_id"], "lrc_sha256": first["lrc_sha256"]}
        other_audio = self.root / "A Other.flac"
        other_audio.write_bytes(b"x")
        other_lrc = self.root / "A Other.lrc"
        other_lrc.write_bytes(self.original)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report.update(audio_path=str(other_audio), output_path=str(other_lrc))
        other = self.root / "A Other.align-report.json"
        other.write_text(json.dumps(report), encoding="utf-8")
        self.server.store = review_server.ReviewStore(self.root, [other, self.report])
        stale = self.request("POST", f"/api/song/{first['index']}/flag", host=REMOTE, token=self.server.remote_token, body=body, headers=PROXY)
        self.assertEqual((stale[0], json.loads(stale[2])["code"]), (409, "song_changed"))
        status, headers, data = self.lookup("file=Song One.flac", **{"If-None-Match": etag})
        self.assertEqual(status, 200, "the old validator must not give a 304 with no index")
        again = json.loads(data)
        self.assertEqual((first["index"], again["index"], again["song_id"], again["lrc_sha256"]), (0, 1, first["song_id"], first["lrc_sha256"]))
        self.assertNotEqual(headers["ETag"], etag)
        self.assertEqual(self.lookup("file=Song One.flac", **{"If-None-Match": headers["ETag"]})[0], 304)
        landed = self.request("POST", f"/api/song/{again['index']}/flag", host=REMOTE, token=self.server.remote_token, body={**body, "song_id": again["song_id"]}, headers=PROXY)
        self.assertEqual(landed[0], 200)
        self.assertEqual([path.name for path in self.root.glob("*.review-flags.jsonl")], ["Song One.review-flags.jsonl"])

    def test_lookup_needs_the_right_token_and_no_origin(self) -> None:
        self.assertEqual(self.request("GET", "/api/remote/lookup?file=x", host=REMOTE, token="local-token", headers=PROXY)[0], 403)
        self.assertEqual(self.request("GET", "/api/remote/lookup?file=Song%20One.flac", token=self.server.remote_token)[0], 403)
        self.assertEqual(self.request("GET", "/api/remote/lookup?file=Song%20One.flac", host=REMOTE, headers=PROXY)[0], 403)
        self.assertEqual(self.request("GET", "/api/remote/lookup?file=Song%20One.flac", host="evil.example", token=self.server.remote_token)[0], 403)

    def test_no_match_is_404_and_ambiguous_is_409(self) -> None:
        status, _h, data = self.lookup("file=nothing.flac")
        self.assertEqual((status, json.loads(data)["code"]), (404, "no_match"))
        other = self.root / "sub"
        other.mkdir()
        (other / "Song One.flac").write_bytes(b"x")
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report.update(audio_path=str(other / "Song One.flac"), output_path=str(other / "Song One.lrc"))
        (other / "Song One.lrc").write_bytes(self.original)
        (other / "Song One.align-report.json").write_text(json.dumps(report), encoding="utf-8")
        self.server.store = review_server.ReviewStore(self.root, [self.report, other / "Song One.align-report.json"])
        status, _h, data = self.lookup("file=Song One.flac")
        payload = json.loads(data)
        self.assertEqual((status, payload["code"], [item["index"] for item in payload["candidates"]]), (409, "ambiguous", [0, 1]))

    def test_title_and_artist_with_duration_when_the_file_name_is_unknown(self) -> None:
        with mock.patch.object(review_remote, "_tags_of", return_value=("Some Title", "Some Artist")):
            self.assertEqual(self.lookup("file=renamed.mp3&title=some%20title&artist=SOME%20ARTIST&duration_ms=101500")[0], 200)
            self.assertEqual(self.lookup("file=renamed.mp3&title=some%20title&artist=SOME%20ARTIST&duration_ms=104000")[0], 404)

    def _lock_is_free(self) -> bool:
        """True when ANOTHER thread can take the store lock now (an RLock is always free to the thread that holds it)."""
        got = []
        def probe():
            if self.server.store.lock.acquire(timeout=1):
                got.append(True)
                self.server.store.lock.release()
        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(5)
        return bool(got)

    def test_title_artist_fallback_reads_tags_outside_the_store_lock_and_caches_them(self) -> None:
        seen = []
        def tags(path):
            seen.append((path, self._lock_is_free()))
            return "Some Title", "Some Artist"
        query = "file=renamed.mp3&title=some%20title&artist=SOME%20ARTIST&duration_ms=101500"
        with mock.patch.object(review_remote, "_tags_of", tags):
            self.assertEqual(self.lookup(query)[0], 200)
            self.assertEqual(self.lookup(query)[0], 200)
        self.assertEqual(seen, [(str(self.audio), True)], "one read, with the lock free; the second lookup used the cache")
        self.audio.write_bytes(b"0123456789-changed")  # size and mtime change: read again
        with mock.patch.object(review_remote, "_tags_of", tags):
            self.assertEqual(self.lookup(query)[0], 200)
        self.assertEqual([free for _p, free in seen], [True, True])

    def test_song_list_changing_during_the_tag_reads_gives_song_changed(self) -> None:
        store = self.server.store
        def tags(path):
            store.songs.insert(0, {**store.songs[0], "report": str(self.root / "A Other.align-report.json")})  # a re-sort while the tags are being read
            return "Some Title", "Some Artist"
        with mock.patch.object(review_remote, "_tags_of", tags):
            status, _h, body = self.lookup("file=renamed.mp3&title=some%20title&artist=SOME%20ARTIST&duration_ms=101500")
        self.assertEqual((status, json.loads(body)["code"]), (409, "song_changed"))

    def test_encoding_uncertain_lrc_gets_the_existing_409_body(self) -> None:
        with mock.patch.object(review_server, "lrc_encoding_uncertain", return_value=True):
            status, _h, data = self.lookup("file=Song One.flac")
        payload = json.loads(data)
        self.assertEqual((status, payload["code"]), (409, "encoding_uncertain"))
        self.assertEqual(payload["message"], review_server.ENCODING_UNCERTAIN_MESSAGE)

    def test_missing_lrc_is_reported(self) -> None:
        self.output.unlink()
        status, _h, data = self.lookup("file=Song One.flac")
        self.assertEqual((status, json.loads(data)["code"]), (404, "lrc_missing"))


class BenchmarkLeakTests(RemoteServerBase):
    """A report whose LRC is a test/benchmark artifact away from its audio must not be served as the song's lyrics (REVIEW-BENCHLEAK)."""

    def make_song(self, name, output_folder="scripts", sidecar=None):
        music = self.root / "Music" / "TUYU"
        music.mkdir(parents=True, exist_ok=True)
        folder = self.root / output_folder
        folder.mkdir(parents=True, exist_ok=True)
        audio = music / f"{name}.flac"
        audio.write_bytes(b"0123456789")
        leaked = folder / "rain_auto_selection_benchmark.lrc"
        leaked.write_bytes(b"[00:01.00]leaked benchmark line\n[00:02.00]second\n")
        if sidecar is not None:
            (music / f"{name}.lrc").write_bytes(sidecar)
        assignments = [{"entry": n, "lrc_tag": f"[00:0{n}.00]", "review_required": True, "verification_status": "review-required",
                        "candidates": [{"time": n + 0.4, "source": "ctc", "score": .9}]} for n in (1, 2)]
        report = self.root / f"{name}.align-report.json"
        report.write_text(json.dumps({"audio_path": str(audio), "ctc_audio_path": str(audio), "output_path": str(leaked), "display_lines": 2,
                                      "timing_entries": 2, "duration_seconds": 10.0, "assignments": assignments}), encoding="utf-8")
        self.server.store = review_server.ReviewStore(self.root, [report])
        return audio, leaked, report

    def lookup(self, name):
        return self.request("GET", "/api/remote/lookup?file=" + name.replace(" ", "%20") + ".flac", host=REMOTE, token=self.server.remote_token, headers=PROXY)

    def test_benchmark_output_without_a_sidecar_is_not_served(self) -> None:
        _audio, leaked, _report = self.make_song("01. rain")
        before = leaked.read_bytes()
        status, _h, data = self.lookup("01. rain")
        self.assertEqual((status, json.loads(data)["code"]), (404, "lrc_missing"))
        detail = json.loads(self.as_local("GET", "/api/song/0")[2])
        self.assertEqual((detail["output_path"], detail["read_only"]), ("", True))
        self.assertEqual(leaked.read_bytes(), before, "the benchmark file is never touched")

    def test_a_sidecar_beside_the_audio_wins_over_a_foreign_output(self) -> None:
        sidecar = b"[00:01.00]reviewed one\n[00:02.00]reviewed two\n"
        audio, leaked, _report = self.make_song("01. rain", sidecar=sidecar)
        status, _h, data = self.lookup("01. rain")
        self.assertEqual(status, 200)
        self.assertIn("reviewed one", json.loads(data)["lrc_text"])
        self.assertNotIn("leaked", json.loads(data)["lrc_text"])
        self.assertEqual(Path(json.loads(self.as_local("GET", "/api/song/0")[2])["output_path"]), audio.with_suffix(".lrc"))

    def test_relocated_rule(self) -> None:
        audio = self.root / "Music" / "a.flac"
        foreign = self.root / "scripts" / "bench.lrc"
        foreign.parent.mkdir()
        audio.parent.mkdir()
        audio.write_bytes(b"x")
        foreign.write_bytes(b"[00:01.00]x\n")
        report = {"audio_path": str(audio), "output_path": str(foreign)}
        self.assertEqual(review_server._relocated(report)["output_path"], "")
        self.assertEqual(review_server._relocated(report)["review_output_rejected"], str(foreign))
        self.assertEqual(review_server._relocated(report, self.root / "scripts")["output_path"], str(foreign), "the folder the user opened keeps its LRC")
        beside = audio.with_suffix(".lrc")
        beside.write_bytes(b"[00:01.00]y\n")
        self.assertEqual(review_server._relocated(report)["output_path"], str(beside))
        same = {"audio_path": str(audio), "output_path": str(beside)}
        self.assertIs(review_server._relocated(same), same, "an LRC beside its audio is left alone")

    def make_report(self, audio, output, name="song"):
        assignments = [{"entry": n, "lrc_tag": f"[00:0{n}.00]", "review_required": True, "verification_status": "review-required",
                        "candidates": [{"time": n + 0.4, "source": "ctc", "score": .9}]} for n in (1, 2)]
        report = self.root / f"{name}.align-report.json"
        report.write_text(json.dumps({"audio_path": str(audio), "ctc_audio_path": str(audio), "output_path": str(output), "display_lines": 2,
                                      "timing_entries": 2, "duration_seconds": 10.0, "assignments": assignments}), encoding="utf-8")
        return report

    def test_an_lrc_bk_output_stays_excluded_when_a_sidecar_replaces_it(self) -> None:
        music = self.root / "Music" / "Album"
        backup = music / "LRC bk"
        backup.mkdir(parents=True)
        audio = music / "song.flac"
        audio.write_bytes(b"0123456789")
        (music / "song.lrc").write_bytes(b"[00:01.00]real\n[00:02.00]two\n")
        (backup / "song.lrc").write_bytes(b"[00:01.00]old\n[00:02.00]two\n")
        reports = self.root / "excluded-reports"
        reports.mkdir()
        report = reports / "song.align-report.json"
        report.write_text(json.dumps({"audio_path": str(audio), "output_path": str(backup / "song.lrc")}), encoding="utf-8")
        found, excluded = review_server._report_files([], reports, anchors={})
        self.assertEqual(([item.name for item in found], [item.name for item in excluded]), ([], [report.name]))

    def test_a_benchmark_report_is_not_a_second_song_beside_the_real_report_of_the_same_audio(self) -> None:
        music = self.root / "Music"
        bench = self.root / "scripts"
        music.mkdir()
        bench.mkdir()
        audio = music / "a.flac"
        audio.write_bytes(b"0123456789")
        sidecar = music / "a.lrc"
        sidecar.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        foreign = bench / "a_benchmark.lrc"
        foreign.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        reports = self.root / "dup-reports"
        reports.mkdir()
        for name, output in (("a--bench", foreign), ("a--real", sidecar)):
            (reports / f"{name}.align-report.json").write_text(json.dumps({"audio_path": str(audio), "output_path": str(output)}), encoding="utf-8")
        anchors = {}
        found, excluded = review_server._report_files([], reports, anchors=anchors)
        self.assertEqual(([item.name for item in found], excluded), (["a--real.align-report.json"], []))
        # the benchmark report alone keeps the current behaviour: the sidecar when there is one, else lrc_missing
        only = self.root / "only-reports"
        only.mkdir()
        (only / "a--bench.align-report.json").write_text(json.dumps({"audio_path": str(audio), "output_path": str(foreign)}), encoding="utf-8")
        found, _excluded = review_server._report_files([], only)
        self.assertEqual([item.name for item in found], ["a--bench.align-report.json"])
        store = review_server.ReviewStore(only, [], scan_report_dir=True)
        self.assertEqual(Path(store.song(0)["output_path"]).resolve(), sidecar.resolve())
        sidecar.unlink()
        store = review_server.ReviewStore(only, [], scan_report_dir=True)
        self.assertEqual(store.song(0)["output_path"], "")

    def make_bench_and_real(self, with_real=True):
        music = self.root / "Music"
        bench = self.root / "scripts"
        music.mkdir()
        bench.mkdir()
        audio = music / "a.flac"
        audio.write_bytes(b"0123456789")
        sidecar = music / "a.lrc"
        sidecar.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        foreign = bench / "a_benchmark.lrc"
        foreign.write_bytes(b"[00:01.00]bench\n[00:02.00]bench\n")
        reports = self.root / "pair-reports"
        reports.mkdir()
        for name, output in (("a--bench", foreign), ("a--real", sidecar)):
            if name == "a--real" and not with_real:
                continue
            (reports / f"{name}.align-report.json").write_text(
                json.dumps({"audio_path": str(audio), "output_path": str(output), "assignments": []}), encoding="utf-8")
        return audio, sidecar, music, reports

    def test_a_foreign_output_report_is_never_a_second_song_in_any_open_mode(self) -> None:
        audio, sidecar, music, reports = self.make_bench_and_real()
        modes = {"scan": [], "flac": [audio], "sidecar": [sidecar], "folder": [music]}
        for mode, targets in modes.items():
            with self.subTest(mode=mode):
                found, _excluded = review_server._report_files(targets, reports, scan_report_dir=not targets, anchors={})
                self.assertEqual([item.name for item in found], ["a--real.align-report.json"])
                store = review_server.ReviewStore(reports, targets, scan_report_dir=not targets)
                pool, _numbers = store.lookup_pool()
                self.assertEqual([Path(song["report"]).name for song in pool], ["a--real.align-report.json"])
                self.assertEqual(Path(pool[0]["output_path"]).resolve(), sidecar.resolve())
        # the remote lookup sees exactly one song, the real one
        self.server.store = review_server.ReviewStore(reports, [audio], scan_report_dir=False)
        status, _h, data = self.lookup("a")
        self.assertEqual(status, 200)
        self.assertIn("one", json.loads(data)["lrc_text"])
        self.assertNotIn("bench", json.loads(data)["lrc_text"])

    def test_a_foreign_output_report_alone_keeps_the_current_behaviour_in_every_open_mode(self) -> None:
        audio, sidecar, music, reports = self.make_bench_and_real(with_real=False)
        for mode, targets in {"scan": [], "flac": [audio], "sidecar": [sidecar], "folder": [music]}.items():
            with self.subTest(mode=mode):
                found, _excluded = review_server._report_files(targets, reports, scan_report_dir=not targets, anchors={})
                self.assertEqual([item.name for item in found], ["a--bench.align-report.json"])
                store = review_server.ReviewStore(reports, targets, scan_report_dir=not targets)
                self.assertEqual(Path(store.song(0)["output_path"]).resolve(), sidecar.resolve())

    def write_report(self, reports, name, audio, output, mtime=None, duration=10.0):
        path = reports / f"{name}.align-report.json"
        data = {"audio_path": str(audio), "output_path": output if isinstance(output, str) else str(output), "assignments": []}
        if duration is not None:  # None: an old report with no duration at all
            data["duration_seconds"] = duration
        path.write_text(json.dumps(data), encoding="utf-8")
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def open_modes(self, audio, sidecar, music):
        return {"scan": [], "flac": [audio], "sidecar": [sidecar], "folder": [music]}

    def listed(self, targets, reports):
        found, _excluded = review_server._report_files(targets, reports, scan_report_dir=not targets, anchors={})
        store = review_server.ReviewStore(reports, targets, scan_report_dir=not targets)
        pool, _numbers = store.lookup_pool()
        return [item.name for item in found], pool

    def lookup_serves(self, reports, targets, stem, duration_ms=10000):
        """(status, code | served lrc text) of the phone lookup over a store opened like this; the phone sends its duration unless duration_ms is None."""
        self.server.store = review_server.ReviewStore(reports, targets, scan_report_dir=not targets)
        status, _h, data = self.request("GET", "/api/remote/lookup?file=" + stem.replace(" ", "%20") + ".flac" + (f"&duration_ms={duration_ms}" if duration_ms is not None else ""),
                                        host=REMOTE, token=self.server.remote_token, headers=PROXY)
        payload = json.loads(data)
        return status, payload.get("code") or payload["lrc_text"]

    def test_f_a_moved_librarys_benchmark_report_is_the_anchored_files_own_report(self) -> None:
        # claude-22-F1 / FIX6b (a): a report whose audio is gone reaches a current audio only through the opened file / sidecar / folder, and never onto a file
        # another (benchmark) report names as its own audio; this shape (Old gone, bench = the current file) is the same one as two albums sharing a track name.
        music = self.root.resolve() / "Music"
        bench = self.root.resolve() / "scripts"
        old = self.root.resolve() / "Old"
        music.mkdir()
        bench.mkdir()
        audio = music / "a.flac"
        audio.write_bytes(b"0123456789")
        sidecar = music / "a.lrc"
        sidecar.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        foreign = bench / "a_benchmark.lrc"
        foreign.write_bytes(b"[00:01.00]bench\n")
        reports = self.root.resolve() / "moved-reports"
        reports.mkdir()
        # aligned where the library used to be (Old no longer exists), then a benchmark run on the current file
        self.write_report(reports, "a--real", old / "a.flac", old / "a.lrc", duration=200.0)  # FIX8: the gone track is another length, or the duration proves nothing
        self.write_report(reports, "a--bench", audio, foreign)
        for mode, targets in self.open_modes(audio, sidecar, music).items():
            with self.subTest(mode=mode):
                names, pool = self.listed(targets, reports)
                served = {Path(song["report"]).name: song for song in pool}
                if targets:  # the anchored file's own report only, bound to the sidecar and editable; the name-only report is never bound to it
                    self.assertEqual(names, ["a--bench.align-report.json"])
                    self.assertEqual(sorted(served), names)
                else:  # scan mode: no anchor, so a moved report stays where it was aligned (unresolved), a lone benchmark report is bound to its sidecar
                    self.assertEqual(names, ["a--bench.align-report.json", "a--real.align-report.json"])
                    self.assertFalse(Path(served["a--real.align-report.json"]["output_path"]).is_file())
                    self.assertEqual(served["a--real.align-report.json"]["read_only_reason"], "lrc-missing")
                self.assertEqual(Path(served["a--bench.align-report.json"]["output_path"]).resolve(), sidecar.resolve())
                self.assertNotEqual(Path(served["a--bench.align-report.json"]["output_path"]).resolve(), foreign.resolve())
                self.assertEqual(self.lookup_serves(reports, targets, "a"), (200, "[00:01.00]one\n[00:02.00]two\n"))
                if not targets:  # scan mode ties on the stem: only a matching duration narrows it to the alive song
                    self.assertEqual(self.lookup_serves(reports, targets, "a", duration_ms=None), (409, "ambiguous"))
                    self.assertEqual(self.lookup_serves(reports, targets, "a", duration_ms=60000), (409, "ambiguous"))

    def test_i_an_owner_in_a_reports_subfolder_counts_in_every_open_mode(self) -> None:
        # claude-27-F1: the owner set is the report set the listing is made from (subfolders, a dragged reports folder), not the top level of report_dir
        audio, sidecar, music, reports = self.make_bench_and_real(with_real=False)
        nested = self.root.resolve() / "pair-reports" / "lyricsee_20261007_traditional"
        nested.mkdir()
        self.write_report(nested, "a--real", audio, sidecar)
        copied = self.root.resolve() / "other-reports"
        copied.mkdir()
        for mode, targets in self.open_modes(audio, sidecar, music).items():
            with self.subTest(mode=mode):
                names, pool = self.listed(targets, reports)
                self.assertEqual(names, ["a--real.align-report.json"])
                self.assertEqual([Path(song["report"]).name for song in pool], names)
                self.assertEqual(self.lookup_serves(reports, targets, "a"), (200, "[00:01.00]one\n[00:02.00]two\n"))
        # the reports folder is dragged and is not the server's report_dir
        found, _excluded = review_server._report_files([reports], copied, scan_report_dir=False, anchors={})
        self.assertEqual([item.name for item in found], ["a--real.align-report.json"])

    def test_j_two_albums_with_one_track_name_never_share_a_report(self) -> None:
        # claude-22-F1: album A (moved away, its audio and output gone) must not own or bind to album B's file of the same name
        first = self.root.resolve() / "AlbumA_old"
        second = self.root.resolve() / "AlbumB"
        bench = self.root.resolve() / "scripts"
        second.mkdir()
        bench.mkdir()
        audio = second / "01. Intro.flac"
        audio.write_bytes(b"0123456789")
        sidecar = second / "01. Intro.lrc"
        sidecar.write_bytes(b"[00:01.00]B\n")
        foreign = bench / "intro_bench.lrc"
        foreign.write_bytes(b"[00:01.00]bench\n")
        reports = self.root.resolve() / "albums-reports"
        reports.mkdir()
        self.write_report(reports, "intro--A-real", first / "01. Intro.flac", first / "01. Intro.lrc", duration=200.0)  # FIX8: the gone track is another length
        self.write_report(reports, "intro--B-bench", audio, foreign)
        for mode, targets in self.open_modes(audio, sidecar, second).items():
            with self.subTest(mode=mode):
                names, pool = self.listed(targets, reports)
                served = {Path(song["report"]).name: song for song in pool}
                self.assertIn("intro--B-bench.align-report.json", names)
                self.assertEqual(Path(served["intro--B-bench.align-report.json"]["output_path"]).resolve(), sidecar.resolve())
                if "intro--A-real.align-report.json" in served:
                    self.assertNotEqual(Path(served["intro--A-real.align-report.json"]["output_path"] or ".").resolve(), sidecar.resolve())
                if targets:
                    self.assertEqual(names, ["intro--B-bench.align-report.json"])
                self.assertEqual(self.lookup_serves(reports, targets, "01. Intro"), (200, "[00:01.00]B\n"))

    def test_k_a_stale_path_benchmark_report_beside_a_current_owner_lists_only_the_owner(self) -> None:
        # claude-27-F2: a benchmark report whose audio path is stale resolves (through the opened file / folder) to the owner's audio and is dropped
        root = self.root.resolve()
        music, scripts, reports = root / "Music", root / "scripts", root / "stale-reports"
        for folder in (music, scripts, reports):
            folder.mkdir()
        audio, sidecar, bench = music / "a.flac", music / "a.lrc", scripts / "a_benchmark.lrc"
        audio.write_bytes(b"0123456789")
        sidecar.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        bench.write_bytes(b"[00:01.00]bench\n")
        self.write_report(reports, "a--real", audio, sidecar)
        self.write_report(reports, "a--bench", root / "Old" / "a.flac", bench, duration=200.0)  # FIX8: the gone track is another length
        for mode, targets in self.open_modes(audio, sidecar, music).items():
            with self.subTest(mode=mode):
                names, pool = self.listed(targets, reports)
                if targets:
                    self.assertEqual(names, ["a--real.align-report.json"])
                else:  # no anchor: the stale report stays where it was aligned, and the phone lookup still finds the one song whose audio exists
                    self.assertEqual(names, ["a--bench.align-report.json", "a--real.align-report.json"])
                served = {Path(song["report"]).name: song for song in pool}
                self.assertEqual(Path(served["a--real.align-report.json"]["output_path"]).resolve(), sidecar.resolve())
                self.assertEqual(self.lookup_serves(reports, targets, "a"), (200, "[00:01.00]one\n[00:02.00]two\n"))
                if not targets:
                    self.assertEqual(self.lookup_serves(reports, targets, "a", duration_ms=None), (409, "ambiguous"))

    def test_m_a_moved_albums_track_never_gets_another_albums_lyrics(self) -> None:
        # claude-27-F1: album A alive + album C moved (audio gone), one stem; the phone plays C's file: 409, never A's lyrics, unless its duration matches the alive song
        root = self.root.resolve()
        first, gone = root / "Music" / "AlbumA", root / "OldLib" / "AlbumC"
        first.mkdir(parents=True)
        reports = root / "probe-reports"
        reports.mkdir()
        (first / "01. Intro.flac").write_bytes(b"0123456789")
        (first / "01. Intro.lrc").write_bytes(b"[00:01.00]ALBUM A\n")
        self.write_report(reports, "intro--A", first / "01. Intro.flac", first / "01. Intro.lrc")
        self.write_report(reports, "intro--C", gone / "01. Intro.flac", gone / "01. Intro.lrc", duration=200.0)  # FIX8: C is a different length from A
        self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=None), (409, "ambiguous"))
        self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=95000), (409, "ambiguous"))
        self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=10500), (200, "[00:01.00]ALBUM A\n"))
        self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=200000), (409, "ambiguous"))  # C's length: not A's
        self.write_report(reports, "intro--C", gone / "01. Intro.flac", gone / "01. Intro.lrc", duration=10.0)  # same length as A: no proof either way
        self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=10500), (409, "ambiguous"))

    def album_pair(self, alive_duration, gone_duration):
        """Album A alive + album C moved, one stem `01. Intro`; the reports' durations are the arguments (None: no duration in the report)."""
        root = self.root.resolve()
        first, gone = root / "Music" / "AlbumA", root / "OldLib" / "AlbumC"
        first.mkdir(parents=True)
        reports = root / "pair-probe-reports"
        reports.mkdir()
        (first / "01. Intro.flac").write_bytes(b"0123456789")
        (first / "01. Intro.lrc").write_bytes(b"[00:01.00]ALBUM A\n")
        self.write_report(reports, "intro--A", first / "01. Intro.flac", first / "01. Intro.lrc", duration=alive_duration)
        self.write_report(reports, "intro--C", gone / "01. Intro.flac", gone / "01. Intro.lrc", duration=gone_duration)
        return reports

    def test_n_no_duration_on_the_alive_song_or_a_junk_request_duration_proves_nothing(self) -> None:
        # claude-22-F1 / claude-27-F1: a report without (or with 0) duration_seconds never narrows to the alive song, whatever the phone sends
        for label, alive_duration in (("missing", None), ("zero", 0.0)):
            reports = self.album_pair(alive_duration, 215.0)
            for duration_ms in (None, 0, -500, 1500, 215, 215000, "nan", "inf", "abc"):
                with self.subTest(alive=label, duration_ms=duration_ms):
                    self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=duration_ms), (409, "ambiguous"))
            shutil.rmtree(reports.parent)

    def test_o_a_junk_request_duration_never_narrows_even_when_the_alive_song_has_one(self) -> None:
        # claude-22-F1: wanted_s must be positive; a 1 s alive report is within the tolerance of 0 / -500 ms, still 409; 1000 ms is the proof
        reports = self.album_pair(1.0, 100.0)
        for duration_ms in (None, 0, -500, "nan", "inf"):
            with self.subTest(duration_ms=duration_ms):
                self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=duration_ms), (409, "ambiguous"))
        self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=1000), (200, "[00:01.00]ALBUM A\n"))

    def test_p_same_length_tracks_give_no_proof(self) -> None:
        # claude-27-F2: alive 215 s + gone 215 s (or within the tolerance): the phone's 215000 ms fits both, so 409; a gone track of another length, or with no duration, leaves the proof
        for gone_duration, expected in ((215.0, (409, "ambiguous")), (216.5, (409, "ambiguous")), (100.0, (200, "[00:01.00]ALBUM A\n")), (None, (200, "[00:01.00]ALBUM A\n"))):
            reports = self.album_pair(215.0, gone_duration)
            with self.subTest(gone=gone_duration):
                self.assertEqual(self.lookup_serves(reports, [], "01. Intro", duration_ms=215000), expected)
            shutil.rmtree(reports.parent)

    def test_l_the_song_identity_rule(self) -> None:
        # the single rule behind every listing path: raw audio that exists; else only through an anchor, never onto another report's own audio
        root = self.root.resolve()
        music, old = root / "Music", root / "Old"
        music.mkdir()
        (music / "a.flac").write_bytes(b"0123456789")
        (music / "b.flac").write_bytes(b"0123456789")
        identity = review_server._song_identity
        gone = {"audio_path": str(old / "a.flac"), "output_path": str(old / "a.lrc")}
        self.assertEqual(identity({"audio_path": str(music / "a.flac")}, None), (music / "a.flac", "raw"))
        self.assertEqual(identity(gone, None), (old / "a.flac", "gone"), "a bare name match with no anchor never resolves")
        self.assertEqual(identity(gone, music, opened=music / "a.flac"), (music / "a.flac", "anchor"))
        self.assertEqual(identity(gone, music, opened=music / "a.lrc"), (music / "a.flac", "anchor"), "the opened sidecar anchors its audio")
        self.assertEqual(identity(gone, music, opened=music / "b.flac"), (old / "a.flac", "gone"), "an opened file that is not this audio nor its sidecar")
        self.assertEqual(identity(gone, music), (music / "a.flac", "anchor"), "an opened folder holding the same-named audio")
        self.assertEqual(identity(gone, music, claimed={review_server._folder_key(music / "a.flac")}), (old / "a.flac", "blocked"),
                         "a file that another report names as its own audio is not taken by name")

    def test_g_several_foreign_output_reports_of_one_audio_without_an_owner_list_only_the_newest(self) -> None:
        music = self.root.resolve() / "Music"
        bench = self.root.resolve() / "scripts"
        music.mkdir()
        bench.mkdir()
        audio = music / "a.flac"
        audio.write_bytes(b"0123456789")
        sidecar = music / "a.lrc"
        sidecar.write_bytes(b"[00:01.00]one\n")
        reports = self.root.resolve() / "two-bench-reports"
        reports.mkdir()
        for number, name in enumerate(("b1", "b2")):
            output = bench / f"a_{name}.lrc"
            output.write_bytes(b"[00:01.00]bench\n")
            self.write_report(reports, f"a--{name}", audio, output, mtime=1_700_000_000 + (1 - number) * 100)  # b1 is the newer one
        for mode, targets in self.open_modes(audio, sidecar, music).items():
            with self.subTest(mode=mode):
                names, pool = self.listed(targets, reports)
                self.assertEqual(names, ["a--b1.align-report.json"])
                self.assertEqual([Path(song["report"]).name for song in pool], ["a--b1.align-report.json"])
                self.assertEqual(Path(pool[0]["output_path"]).resolve(), sidecar.resolve())

    def test_h_a_report_without_an_output_is_no_owner_and_hides_nothing(self) -> None:
        music = self.root.resolve() / "Music"
        bench = self.root.resolve() / "scripts"
        music.mkdir()
        bench.mkdir()
        audio = music / "a.flac"
        audio.write_bytes(b"0123456789")
        sidecar = music / "a.lrc"
        sidecar.write_bytes(b"[00:01.00]one\n")
        foreign = bench / "a_b1.lrc"
        foreign.write_bytes(b"[00:01.00]bench\n")
        for label, empty in (("empty", ""),):
            reports = self.root.resolve() / f"{label}-reports"
            reports.mkdir()
            self.write_report(reports, "a--b1", audio, foreign)
            self.write_report(reports, "a--empty", audio, empty)
            both = ["a--b1.align-report.json", "a--empty.align-report.json"]
            expected = {"scan": both, "flac": both, "folder": both, "sidecar": ["a--b1.align-report.json"]}
            for mode, targets in self.open_modes(audio, sidecar, music).items():
                with self.subTest(label=label, mode=mode):
                    names, pool = self.listed(targets, reports)
                    self.assertEqual(names, expected[mode])
                    self.assertEqual(sorted(Path(song["report"]).name for song in pool), expected[mode])
        # a report with no output key at all is no owner either
        reports = self.root.resolve() / "nokey-reports"
        reports.mkdir()
        self.write_report(reports, "a--b1", audio, foreign)
        (reports / "a--nokey.align-report.json").write_text(json.dumps({"audio_path": str(audio), "assignments": []}), encoding="utf-8")
        for mode, targets in self.open_modes(audio, sidecar, music).items():
            with self.subTest(label="nokey", mode=mode):
                names, _pool = self.listed(targets, reports)
                self.assertIn("a--b1.align-report.json", names)

    def test_an_lrc_beside_the_reports_original_audio_is_kept_when_the_audio_is_opened_from_a_copy(self) -> None:
        original = self.root / "Music" / "Album"
        copy = self.root / "Copy"
        original.mkdir(parents=True)
        copy.mkdir()
        (original / "song.flac").write_bytes(b"0123456789")
        (copy / "song.flac").write_bytes(b"0123456789")
        lrc = original / "song.lrc"
        lrc.write_bytes(b"[00:01.00]real\n[00:02.00]two\n")
        moved = review_server._relocated({"audio_path": str(original / "song.flac"), "output_path": str(lrc)}, copy)
        self.assertEqual(moved["audio_path"], str(copy / "song.flac"))
        self.assertEqual(moved.get("output_path", str(lrc)), str(lrc))
        self.assertNotIn("review_output_rejected", moved)

    def test_a_save_keeps_the_lrc_of_the_folder_the_user_opened_editable(self) -> None:
        music = self.root.resolve() / "Music"
        lyrics = self.root.resolve() / "Lyrics"
        music.mkdir()
        lyrics.mkdir()
        audio = music / "a.flac"
        audio.write_bytes(b"0123456789")
        lrc = lyrics / "a.lrc"
        lrc.write_bytes(b"[00:01.00]one\n[00:02.00]two\n")
        self.make_report(audio, lrc, "a")
        self.server.store = review_server.ReviewStore(self.root, [lrc], scan_report_dir=False)
        detail = json.loads(self.as_local("GET", "/api/song/0")[2])
        self.assertEqual((Path(detail["output_path"]), detail["read_only"]), (lrc, False))
        edits = [{"entry": 1, "cs": 150, "source": "manual", "nudge_cs": 10, "line_key": detail["rows"][0]["line_key"]}]
        status, _h, data = self.as_local("POST", "/api/song/0/save", {"base_sha256": detail["base_sha256"], "edits": edits})
        self.assertEqual(status, 200, data)
        saved = json.loads(data)
        self.assertEqual((Path(saved["output_path"]), saved["read_only"]), (lrc, False), "the saving page keeps an editable song")
        self.assertIn(b"[00:01.50]one", lrc.read_bytes())

    def _copy_song(self):
        """A report aligned beside the original folder, the audio opened from a copy folder: the LRC beside the original audio is the song's own."""
        original = self.root.resolve() / "Music" / "Album"
        copy = self.root.resolve() / "Copy"
        original.mkdir(parents=True)
        copy.mkdir()
        (original / "song.flac").write_bytes(b"0123456789")
        (copy / "song.flac").write_bytes(b"0123456789")
        lrc = original / "song.lrc"
        lrc.write_bytes("[00:01.00]\u4f53\u4e00\n[00:02.00]two\n".encode("utf-8"))
        self.make_report(original / "song.flac", lrc, "song")
        self.server.store = review_server.ReviewStore(self.root, [copy / "song.flac"], scan_report_dir=False)
        detail = json.loads(self.as_local("GET", "/api/song/0")[2])
        self.assertEqual((Path(detail["output_path"]), detail["read_only"]), (lrc, False), "the first load keeps the LRC")
        return lrc, detail

    def test_a_save_on_a_song_opened_from_a_copy_keeps_the_original_lrc_editable(self) -> None:
        lrc, detail = self._copy_song()
        edits = [{"entry": 1, "cs": 150, "source": "manual", "nudge_cs": 10, "line_key": detail["rows"][0]["line_key"]}]
        status, _h, data = self.as_local("POST", "/api/song/0/save", {"base_sha256": detail["base_sha256"], "edits": edits})
        self.assertEqual(status, 200, data)
        saved = json.loads(data)
        self.assertEqual((Path(saved["output_path"]), saved["read_only"]), (lrc, False))
        self.assertIn(b"[00:01.50]", lrc.read_bytes())
        again = json.loads(self.as_local("GET", "/api/song/0")[2])
        self.assertEqual((Path(again["output_path"]), again["read_only"]), (lrc, False))

    def test_a_convert_on_a_song_opened_from_a_copy_keeps_the_original_lrc_editable(self) -> None:
        lrc, detail = self._copy_song()
        status, _h, data = self.as_local("POST", "/api/song/0/convert", {"base_sha256": detail["base_sha256"], "entries": [1], "lines": [], "headers": []})
        self.assertEqual(status, 200, data)
        converted = json.loads(data)
        self.assertEqual((Path(converted["output_path"]), converted["read_only"]), (lrc, False))
        self.assertIn(("\u9ad4\u4e00").encode("utf-8"), lrc.read_bytes())

    def test_relocated_is_idempotent_for_the_copy_and_benchmark_shapes(self) -> None:
        original = self.root / "Music" / "Album"
        copy = self.root / "Copy"
        scripts = self.root / "scripts"
        for folder in (original, copy, scripts):
            folder.mkdir(parents=True)
        for folder in (original, copy):
            (folder / "song.flac").write_bytes(b"x")
        (original / "song.lrc").write_bytes(b"[00:01.00]a\n")
        (scripts / "bench.lrc").write_bytes(b"[00:01.00]b\n")
        for report, anchor in (({"audio_path": str(original / "song.flac"), "output_path": str(original / "song.lrc")}, copy),
                               ({"audio_path": str(original / "song.flac"), "output_path": str(scripts / "bench.lrc")}, None),
                               ({"audio_path": str(original / "song.flac"), "output_path": str(scripts / "bench.lrc")}, scripts)):
            once = review_server._relocated(report, anchor)
            self.assertEqual(review_server._relocated(once, anchor), once)
            self.assertEqual(review_server._relocated(review_server._relocated(once, anchor), anchor), once)

    def test_a_dragged_sidecar_finds_its_song_when_the_report_names_a_foreign_output(self) -> None:
        audio, leaked, report = self.make_song("01. rain", sidecar=b"[00:01.00]reviewed one\n[00:02.00]two\n")
        found, _excluded = review_server._report_files([audio.with_suffix(".lrc")], self.root, scan_report_dir=False)
        self.assertEqual(found, [report])
        anchors = {}
        found, _excluded = review_server._report_files([leaked], self.root, scan_report_dir=False, anchors=anchors)
        self.assertEqual((found, anchors), ([report], {report: leaked.parent.resolve()}), "a dragged benchmark file is a folder the user opened")


class FlagTests(RemoteServerBase):
    def flag(self, body, remote=True, **kwargs):
        if remote:
            return self.request("POST", "/api/song/0/flag", host=REMOTE, token=self.server.remote_token, origin=kwargs.get("origin"), body=body, headers=PROXY)
        return self.request("POST", "/api/song/0/flag", token="local-token", origin=kwargs.get("origin"), body=body)

    def lines(self):
        return [json.loads(line) for line in self.flag_file().read_bytes().split(b"\n") if line]

    def test_flag_is_idempotent_and_appends_one_record(self) -> None:
        body = self.flag_body(note="音が遅い")
        status, _h, data = self.flag(body)
        self.assertEqual((status, json.loads(data)["duplicate"], json.loads(data)["stale"]), (200, False, False))
        first = self.flag_file().read_bytes()
        status, _h, data = self.flag(body)
        self.assertEqual((status, json.loads(data)["duplicate"]), (200, True))
        self.assertEqual(self.flag_file().read_bytes(), first)
        record = self.lines()[0]
        self.assertEqual((record["type"], record["flag_id"], record["note"], record["device"], record["via"]), ("flag", "flag-0001-aaaa", "音が遅い", "XQ-FS72", "remote"))
        self.assertEqual(self.flag(self.flag_body("flag-0002-bbbb"), remote=False)[0], 200)
        self.assertEqual([item["via"] for item in self.lines()], ["remote", "local"])
        self.assertEqual(first, self.flag_file().read_bytes()[:len(first)], "old lines are never rewritten")

    def test_origin_rules_for_flags(self) -> None:
        self.assertEqual(self.flag(self.flag_body("flag-orig-0001"), origin=None)[0], 200)
        self.assertEqual(self.flag(self.flag_body("flag-orig-0002"), origin=REMOTE_ORIGIN)[0], 200)
        self.assertEqual(self.flag(self.flag_body("flag-orig-0003"), origin="https://evil.example")[0], 403)
        self.assertEqual(self.flag(self.flag_body("flag-orig-0004"), origin=f"http://{self.local}")[0], 403)
        self.assertEqual(self.flag(self.flag_body("flag-orig-0005"), remote=False, origin=None)[0], 200)
        self.assertEqual(self.flag(self.flag_body("flag-orig-0006"), remote=False, origin="https://evil.example")[0], 403)
        self.assertEqual(self.flag(self.flag_body("flag-orig-0007"), remote=False, origin=REMOTE_ORIGIN)[0], 403)
        self.assertEqual([item["flag_id"] for item in self.lines()], ["flag-orig-0001", "flag-orig-0002", "flag-orig-0005"])
        # token still required, and the local token does not work on the remote host
        self.assertEqual(self.request("POST", "/api/song/0/flag", host=REMOTE, token="local-token", body=self.flag_body("flag-orig-0008"), headers=PROXY)[0], 403)
        self.assertEqual(self.request("POST", "/api/song/0/flag", host=REMOTE, body=self.flag_body("flag-orig-0009"), headers=PROXY)[0], 403)
        # absent Origin is allowed only for flags: every other write still needs the page's own origin
        self.assertEqual(self.request("POST", "/api/song/0/flag-resolve", host=REMOTE, token=self.server.remote_token, body={"flag_id": "flag-orig-0001"}, headers=PROXY)[0], 403)
        self.assertEqual(self.request("POST", "/api/song/0/decision", host=REMOTE, token=self.server.remote_token, body={"entry": 1, "decision": "keep"}, headers=PROXY)[0], 403)

    def test_flag_for_a_song_that_moved_is_refused_and_lands_after_a_new_lookup(self) -> None:
        looked_up = json.loads(self.request("GET", "/api/remote/lookup?file=Song%20One.flac", host=REMOTE, token=self.server.remote_token, headers=PROXY)[2])
        self.assertEqual((looked_up["index"], looked_up["song_id"]), (0, self.detail()["report"]))
        # the list is rebuilt and a new song sorts before the looked-up one: index 0 is now another song
        other_audio = self.root / "A Other.flac"
        other_audio.write_bytes(b"x")
        other_lrc = self.root / "A Other.lrc"
        other_lrc.write_bytes(self.original)
        other = self.root / "A Other.align-report.json"
        data = json.loads(self.report.read_text(encoding="utf-8"))
        data.update(audio_path=str(other_audio), output_path=str(other_lrc))
        other.write_text(json.dumps(data), encoding="utf-8")
        self.server.store = review_server.ReviewStore(self.root, [other, self.report])
        body = {**self.flag_body("flag-moved-001"), "song_id": looked_up["song_id"], "lrc_sha256": looked_up["lrc_sha256"]}
        status, _h, data = self.flag(body)
        self.assertEqual((status, json.loads(data)["code"]), (409, "song_changed"))
        self.assertEqual(sorted(path.name for path in self.root.glob("*.review-flags.jsonl")), [])
        again = json.loads(self.request("GET", "/api/remote/lookup?file=Song%20One.flac", host=REMOTE, token=self.server.remote_token, headers=PROXY)[2])
        self.assertEqual((again["index"], again["song_id"]), (1, looked_up["song_id"]))
        retry = self.request("POST", f"/api/song/{again['index']}/flag", host=REMOTE, token=self.server.remote_token, body={**body, "song_id": again["song_id"]}, headers=PROXY)
        self.assertEqual(retry[0], 200)
        self.assertEqual([path.name for path in self.root.glob("*.review-flags.jsonl")], ["Song One.review-flags.jsonl"])
        self.assertEqual(self.request("POST", f"/api/song/{again['index']}/flag", host=REMOTE, token=self.server.remote_token, body={**body, "song_id": again["song_id"]}, headers=PROXY)[0], 200)
        self.assertEqual(len(self.lines()), 1)

    def test_flag_requires_song_id(self) -> None:
        body = self.flag_body("flag-nosong-01")
        del body["song_id"]
        self.assertEqual(self.flag(body)[0], 400)
        self.assertEqual(self.flag({**body, "song_id": ""})[0], 400)
        self.assertEqual(self.flag({**body, "song_id": 5})[0], 400)
        self.assertEqual(self.flag({**body, "song_id": str(self.root / "elsewhere.align-report.json")})[0], 409)
        self.assertFalse(self.flag_file().exists())

    def test_resolve_checks_song_id_when_sent(self) -> None:
        self.flag(self.flag_body("flag-rsid-0001"))
        before = self.flag_file().read_bytes()
        status, _h, data = self.as_local("POST", "/api/song/0/flag-resolve", {"flag_id": "flag-rsid-0001", "song_id": str(self.root / "elsewhere.align-report.json")})
        self.assertEqual((status, json.loads(data)["code"]), (409, "song_changed"))
        self.assertEqual(self.flag_file().read_bytes(), before)
        self.assertEqual(self.as_local("POST", "/api/song/0/flag-resolve", {"flag_id": "flag-rsid-0001", "song_id": self.detail()["report"]})[0], 200)

    def test_stale_sha_is_accepted_and_recorded(self) -> None:
        status, _h, data = self.flag(self.flag_body("flag-stale-001", lrc_sha256="0" * 64))
        self.assertEqual((status, json.loads(data)["stale"]), (200, True))
        self.assertTrue(self.lines()[0]["stale"])
        detail = self.detail()  # a hash that matches no LRC of this song proves nothing: the flag is listed on the song header, never put on a line
        self.assertNotIn("phone_flag", detail["rows"][0])
        self.assertEqual([(item["flag_id"], item["stale"]) for item in detail["flags"]["unmatched"]], [("flag-stale-001", True)])

    def test_validation(self) -> None:
        good = self.flag_body("flag-valid-001")
        for change in ({"flag_id": "short"}, {"flag_id": "has space in it"}, {"flag_id": 7}, {"entry": 0}, {"entry": True}, {"entry": "1"}, {"position_s": -1},
                       {"position_s": 1e9}, {"position_s": "1"}, {"lrc_sha256": "abc"}, {"device": ""}, {"device": "x" * 65}, {"note": "n" * 201}, {"note": 5},
                       {"line_key": ""}, {"extra": 1}):
            with self.subTest(change=change):
                status, _h, _d = self.flag({**good, **change})
                self.assertEqual(status, 400)
        missing = dict(good)
        del missing["device"]
        self.assertEqual(self.flag(missing)[0], 400)
        self.assertFalse(self.flag_file().exists())

    def test_flagged_row_joins_the_review_queue_and_counts(self) -> None:
        self.assertEqual(self.flag(self.flag_body("flag-queue-001", row=1, note="x"))[0], 200)
        detail = self.detail()
        flagged = detail["rows"][1]
        self.assertEqual((flagged["review"], flagged["risk"], flagged["risk_basis"]), ("REVIEW", "high", "phone-flag"))
        self.assertIn("phone-flag", flagged["reason_codes"])
        self.assertEqual((flagged["phone_flag"]["flag_id"], flagged["phone_flag"]["note"], flagged["phone_flag"]["position_s"]), ("flag-queue-001", "x", 1.25))
        self.assertNotIn("phone_flag", detail["rows"][0])
        self.assertEqual((flagged["phone_flag_ids"], flagged["phone_flag_count"]), (["flag-queue-001"], 1))
        self.assertEqual(detail["flags"], {"active": 1, "unmatched": []})
        self.assertEqual(detail["review_rows"], sum(row["review"] == "REVIEW" for row in detail["rows"]))
        listing = json.loads(self.as_local("GET", "/api/songs")[2])[0]
        self.assertEqual(listing["review_rows"], detail["review_rows"])

    def test_flag_raises_an_unmarked_row_to_review(self) -> None:
        song = {"edits": str(self.root / "x.review-edits.json"), "rows": [
            {"entry": 1, "line_key": "0:aa", "review": "OK", "risk": "low", "reason_codes": [], "reason": ""},
            {"entry": 2, "line_key": "1:bb", "review": "OK", "risk": "low", "reason_codes": [], "reason": ""}], "review_rows": 0}
        review_remote.append_record(review_remote.flags_path(song["edits"]), {"type": "flag", "flag_id": "flag-unmark-01", "line_key": "1:bb", "entry": 2, "position_s": 3.0, "note": "", "device": "d", "lrc_sha256": "a" * 64})
        song["base_sha256"] = "a" * 64
        review_server._apply_flags(song)
        self.assertEqual([row["review"] for row in song["rows"]], ["OK", "REVIEW"])
        self.assertEqual(song["review_rows"], 1)
        self.assertEqual(song["rows"][1]["risk"], "high")

    def test_resolve_appends_and_clears_the_chip_but_keeps_the_flag(self) -> None:
        self.flag(self.flag_body("flag-res-0001"))
        size = len(self.flag_file().read_bytes())
        status, _h, data = self.as_local("POST", "/api/song/0/flag-resolve", {"flag_id": "flag-res-0001"})
        payload = json.loads(data)
        self.assertEqual((status, payload["duplicate"], payload["song"]["flags"]["active"]), (200, False, 0))
        self.assertNotIn("phone_flag", payload["song"]["rows"][0])
        self.assertEqual(self.lines()[0]["type"], "flag")
        self.assertEqual(self.lines()[1]["type"], "resolve")
        self.assertEqual(self.lines()[1]["flag_id"], "flag-res-0001")
        self.assertIn("resolved_at", self.lines()[1])
        self.assertEqual(len(self.flag_file().read_bytes()) > size, True)
        before = self.flag_file().read_bytes()
        self.assertEqual(json.loads(self.as_local("POST", "/api/song/0/flag-resolve", {"flag_id": "flag-res-0001"})[2])["duplicate"], True)
        self.assertEqual(self.flag_file().read_bytes(), before)
        self.assertEqual(self.as_local("POST", "/api/song/0/flag-resolve", {"flag_id": "never-seen-id"})[0], 404)
        self.assertEqual(self.as_local("POST", "/api/song/0/flag-resolve", {"flag_id": 5})[0], 400)
        self.assertEqual(self.as_remote("POST", "/api/song/0/flag-resolve", {"flag_id": "flag-res-0001"})[0], 200)  # remote page may resolve (has Origin)
        self.assertEqual(self.detail()["flags"]["active"], 0)

    def test_flags_survive_a_restart_and_an_lrc_save(self) -> None:
        self.flag(self.flag_body("flag-keep-0001", row=2))
        self.server.store = review_server.ReviewStore(self.root, [self.report])  # a restarted server
        self.assertEqual(self.detail()["rows"][2]["phone_flag"]["flag_id"], "flag-keep-0001")
        detail = self.detail()
        edits = [{"entry": 1, "cs": 110, "source": "manual", "nudge_cs": 10, "line_key": detail["rows"][0]["line_key"]}]
        self.assertEqual(self.as_local("POST", "/api/song/0/save", {"base_sha256": detail["base_sha256"], "edits": edits})[0], 200)
        after = self.detail()
        self.assertEqual(after["rows"][2]["phone_flag"]["flag_id"], "flag-keep-0001")
        self.assertEqual(after["flags"]["active"], 1)

    def test_flag_follows_its_line_when_the_index_shifts_and_is_listed_when_the_line_is_gone(self) -> None:
        self.flag(self.flag_body("flag-move-0001", row=2))
        self.flag(self.flag_body("flag-gone-0001", row=3))
        raw = self.output.read_bytes()
        self.output.write_bytes(raw.replace(b"[00:04.00]four\n", b"").replace(b"[00:01.00]one\n", b"[00:01.00]one\n[00:01.50]inserted\n"))
        self.store.song(0)  # the page's version poll would do this
        detail = self.detail()
        bound = {row["phone_flag"]["flag_id"]: row for row in detail["rows"] if "phone_flag" in row}
        self.assertEqual(list(bound), ["flag-move-0001"])
        self.assertIn("three", bound["flag-move-0001"]["lyric"])
        self.assertEqual([item["flag_id"] for item in detail["flags"]["unmatched"]], ["flag-gone-0001"])
        self.assertEqual(detail["flags"]["active"], 2)
        self.assertEqual(self.flag_file().read_bytes().count(b"\n"), 2, "nothing was dropped from the sidecar")

    # --- r4 fixes: a phone flag is never shown on a line EvanOG did not flag ---------------------------------------------------------------

    SHA0, SHA1, SHA2 = "0" * 64, "1" * 64, "2" * 64

    @staticmethod
    def _rows(*keys):
        return [{"entry": n, "line_key": key} for n, key in enumerate(keys, start=1)]

    def _flag(self, flag_id, key, sha, **extra):
        return {"type": "flag", "flag_id": flag_id, "line_key": key, "entry": 1, "position_s": 1.0, "lrc_sha256": sha, "device": "d", **extra}

    def _bind(self, records, rows, current):
        return review_remote.bind_flags(rows, review_remote.active_flags(records), current)

    def test_repeated_chorus_flag_follows_the_flagged_repetition_through_a_rebind(self) -> None:
        # claude-21 probe A: lines 3 and 4 are both "la la" (hash h); the first one is flagged, then line 1 is deleted by a save.
        records = [self._flag("f1", "3:h", self.SHA0), review_remote.rebind_record(self.SHA0, self.SHA1, {"1:a": None, "2:b": "1:b", "3:h": "2:h", "4:h": "3:h"})]
        bound, unmatched = self._bind(records, self._rows("0:z", "1:b", "2:h", "3:h"), self.SHA1)
        self.assertEqual(({k: [f["flag_id"] for f in v] for k, v in bound.items()}, unmatched), ({3: ["f1"]}, []))
        # without the record the same file is unverified and a repeated text is not guessed
        bound, unmatched = self._bind(records[:1], self._rows("0:z", "1:b", "2:h", "3:h"), self.SHA1)
        self.assertEqual((bound, [f["flag_id"] for f in unmatched]), ({}, ["f1"]))

    def test_a_deleted_line_is_unmatched_even_when_its_text_is_elsewhere(self) -> None:
        # claude-21 probe B: the flagged line 2:h is deleted, the same lyric stays once at 9:h
        records = [self._flag("f2", "2:h", self.SHA0, text_unique=False), review_remote.rebind_record(self.SHA0, self.SHA1, {"2:h": None, "10:h": "9:h"})]
        bound, unmatched = self._bind(records, self._rows("0:a", "9:h"), self.SHA1)
        self.assertEqual((bound, [f["flag_id"] for f in unmatched]), ({}, ["f2"]))
        # a unique text does not rescue a flag whose line was deleted by a save either
        records[0]["text_unique"] = True
        self.assertEqual(self._bind(records, self._rows("0:a", "9:h"), self.SHA1)[0], {})

    def test_text_fallback_needs_a_text_that_was_unique_at_flag_time(self) -> None:
        # claude-22 F3 trace: the flag on the second chorus line (5:chorus) must not move to the only remaining copy
        rows = self._rows("0:aaa", "1:chorus", "2:bbb")
        for extra in ({}, {"text_unique": None}, {"text_unique": False}):
            with self.subTest(extra=extra):
                self.assertEqual(self._bind([self._flag("f3", "5:chorus", self.SHA0, **extra)], rows, self.SHA1)[0], {})
        bound, _u = self._bind([self._flag("f3", "5:chorus", self.SHA0, text_unique=True)], rows, self.SHA1)
        self.assertEqual(list(bound), [2])  # unique then and unique now: the hand edit is followed
        twice = self._rows("0:aaa", "1:chorus", "2:chorus")
        self.assertEqual(self._bind([self._flag("f3", "5:chorus", self.SHA0, text_unique=True)], twice, self.SHA1)[0], {})

    def test_exact_key_with_a_different_hash_is_unverified(self) -> None:
        rows = self._rows("0:aa", "1:h", "2:h")
        self.assertEqual(self._bind([self._flag("f4", "1:h", self.SHA0)], rows, self.SHA1)[0], {})
        self.assertEqual(list(self._bind([self._flag("f4", "1:h", self.SHA1)], rows, self.SHA1)[0]), [2])  # the hash it was made against is current

    def test_rebinds_chain_in_order_and_a_late_flag_made_on_an_old_hash_follows_them(self) -> None:
        records = [self._flag("f5", "3:h", self.SHA0),
                   review_remote.rebind_record(self.SHA0, self.SHA1, {"3:h": "2:h", "4:h": "3:h"}),
                   review_remote.rebind_record(self.SHA1, self.SHA2, {"2:h": "1:h", "3:h": "2:h"}),
                   self._flag("f6", "4:h", self.SHA0)]  # a phone that had loaded the old text
        bound, unmatched = self._bind(records, self._rows("0:z", "1:h", "2:h"), self.SHA2)
        self.assertEqual(({k: [f["flag_id"] for f in v] for k, v in bound.items()}, unmatched), ({2: ["f5"], 3: ["f6"]}, []))
        before = [json.dumps(r, sort_keys=True) for r in records]
        review_remote.active_flags(records)
        self.assertEqual(before, [json.dumps(r, sort_keys=True) for r in records], "the original records are not changed")

    def _chorus_song(self):
        lines = [b"[ar:test]", b"[00:00.00]title", b"[00:01.00]one", b"[00:02.00]la la", b"[00:03.00]la la", b"[00:04.00]four", b""]
        self.output.write_bytes(b"\xef\xbb\xbf" + b"\n".join(lines))
        self.server.store = review_server.ReviewStore(self.root, [self.report])

    def _save(self, edits=(), deletes=()):
        detail = self.detail()
        body = {"base_sha256": detail["base_sha256"], "edits": list(edits)}
        if deletes:
            body["deletes"] = [{"entry": entry, "line_key": detail["rows"][entry - 1]["line_key"]} for entry in deletes]
        status, _h, data = self.as_local("POST", "/api/song/0/save", body)
        self.assertEqual(status, 200, data)
        return json.loads(data)

    def _flags_on(self, detail):
        return {row["entry"]: row["phone_flag"]["flag_id"] for row in detail["rows"] if "phone_flag" in row}

    def test_delete_above_a_flagged_repetition_keeps_the_flag_on_it(self) -> None:
        self._chorus_song()
        self.assertEqual(self.flag(self.flag_body("flag-chor-0001", row=1))[0], 200)  # the first "la la"
        self.assertEqual(self._flags_on(self.detail()), {2: "flag-chor-0001"})
        result = self._save(deletes=[1])
        self.assertEqual(self._flags_on(result), {1: "flag-chor-0001"})
        self.assertEqual(result["flags"]["unmatched"], [])
        self.assertEqual(self._flags_on(self.detail()), {1: "flag-chor-0001"})
        self.assertEqual([r["type"] for r in self.lines()], ["flag", "rebind"])
        self.assertEqual(set(self.lines()[1]), {"type", "from_sha256", "to_sha256", "map", "recorded_at"})

    def test_deleting_the_flagged_repetition_lists_the_flag_instead_of_moving_it(self) -> None:
        self._chorus_song()
        self.flag(self.flag_body("flag-chor-0002", row=1))
        result = self._save(deletes=[2])
        self.assertEqual(self._flags_on(result), {})
        self.assertEqual([item["flag_id"] for item in result["flags"]["unmatched"]], ["flag-chor-0002"])
        self.assertEqual([item["flag_id"] for item in self.detail()["flags"]["unmatched"]], ["flag-chor-0002"])

    def test_rebind_across_two_successive_saves_and_a_timing_only_save(self) -> None:
        self._chorus_song()
        self.flag(self.flag_body("flag-chor-0003", row=2))  # the second "la la"
        self.flag(self.flag_body("flag-uniq-0001", row=3))  # "four", a unique line
        self._save(deletes=[1])
        after_two = self._save(edits=[{"entry": 1, "cs": 210, "source": "manual", "nudge_cs": 10, "line_key": self.detail()["rows"][0]["line_key"]}])
        self.assertEqual(self._flags_on(after_two), {2: "flag-chor-0003", 3: "flag-uniq-0001"})
        result = self._save(deletes=[1])  # the first "la la" goes too
        self.assertEqual(self._flags_on(result), {1: "flag-chor-0003", 2: "flag-uniq-0001"})
        self.assertEqual([r["type"] for r in self.lines()], ["flag", "flag", "rebind", "rebind", "rebind"])
        self.assertEqual(self._flags_on(self.detail()), {1: "flag-chor-0003", 2: "flag-uniq-0001"})

    def test_flag_on_a_unique_line_survives_an_insert_above_it(self) -> None:
        self.flag(self.flag_body("flag-ins-00001", row=3))
        self.output.write_bytes(self.output.read_bytes().replace(b"[00:01.00]one\n", b"[00:01.00]one\n[00:01.50]inserted\n"))
        self.store.song(0)
        detail = self.detail()
        self.assertEqual(self._flags_on(detail), {5: "flag-ins-00001"})
        self.assertIn("four", detail["rows"][4]["lyric"])
        self.assertEqual(detail["flags"]["unmatched"], [])

    def test_torn_last_line_is_skipped_and_not_rewritten(self) -> None:
        self.flag(self.flag_body("flag-torn-0001"))
        with self.flag_file().open("ab") as handle:
            handle.write(b'{"type": "flag", "flag_id": "half')
        self.assertEqual(self.detail()["flags"]["active"], 1)
        self.assertEqual(self.flag(self.flag_body("flag-torn-0002"))[0], 200)
        self.assertEqual([item["flag_id"] for item in review_remote.active_flags(review_remote.read_records(self.flag_file()))], ["flag-torn-0001", "flag-torn-0002"])

    def test_read_only_server_refuses_flags(self) -> None:
        self.server.store.read_only = True
        self.assertEqual(self.flag(self.flag_body("flag-ro-00001"))[0], 403)
        self.assertFalse(self.flag_file().exists())

    def test_flags_and_token_never_reach_the_exported_tag(self) -> None:
        try:
            import mutagen.flac
        except ImportError:
            self.skipTest("needs mutagen")
        if shutil.which(review_server.runtime_paths.ffmpeg()) is None:
            self.skipTest("needs ffmpeg")
        subprocess.run([review_server.runtime_paths.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "flac", str(self.audio)],
                       check=True, creationflags=review_server.lyrics_tag_export.PROC_FLAGS)
        self.server.store.refresh_if_changed()
        self.flag(self.flag_body("flag-tag-00001", note="secret-note-text"))
        lrc_before = self.output.read_bytes()
        status, _h, data = self.as_remote("POST", "/api/song/0/export", {"audio": "Song One.flac", "song_id": str(self.store.songs[0]["report"])})
        self.assertEqual(status, 200, data)
        text = mutagen.flac.FLAC(str(self.audio))["LYRICS"][0]
        self.assertEqual(text, review_server.lyrics_tag_export.lrc_text(lrc_before))
        for forbidden in ("secret-note-text", "flag-tag-00001", self.server.remote_token, "phone", "XQ-FS72"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(self.output.read_bytes(), lrc_before)


if __name__ == "__main__":
    unittest.main()
