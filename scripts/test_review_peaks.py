from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import review_peaks


def write_tone(path, rate=44100, channels=2, tone=(1.0, 1.2), seconds=2.5):
    import numpy
    import soundfile
    times = numpy.arange(int(rate * seconds)) / rate
    mono = numpy.where((times >= tone[0]) & (times < tone[1]), 0.8, 0.0).astype("float32")
    data = numpy.stack([mono] * channels, axis=1) if channels > 1 else mono
    soundfile.write(str(path), data, rate, subtype="PCM_16", format="WAV" if str(path).endswith(".wav") else "FLAC")


def fake_store(*songs, export_active=False):
    return SimpleNamespace(songs=list(songs), export_status={"active": export_active}, reload_progress={"active": False})


def entries(folder):
    return sorted(Path(folder).glob("*.pk"))


def header_of(path):
    return json.loads(Path(path).read_bytes().split(b"\n", 1)[0])


class PeaksCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.flac = self.root / "song.flac"
        write_tone(self.flac)
        with review_peaks._MEMORY_LOCK:
            review_peaks._MEMORY.clear()

    def test_build_entry_stores_one_int8_pair_per_centisecond(self) -> None:
        target = review_peaks.build_entry(self.cache, self.flac, "flac")
        raw = target.read_bytes()
        header = json.loads(raw.split(b"\n", 1)[0])
        self.assertEqual((header["bins"], header["rate"], header["source"], header["bins_per_second"]), (250, 44100, "flac", 100))
        self.assertEqual(len(raw), len(raw.split(b"\n", 1)[0]) + 1 + 500)
        header, table = review_peaks.load_entry(self.cache, self.flac)
        self.assertEqual(table.shape, (250, 2))
        self.assertTrue((table[102:118, 1] > 90).all())  # 0.8 * 127
        self.assertTrue((table[:99] == 0).all() and (table[122:] == 0).all())

    def test_window_from_cache_matches_the_direct_decode(self) -> None:
        import review_server
        review_peaks.build_entry(self.cache, self.flac, "flac")
        entry = review_peaks.load_entry(self.cache, self.flac)
        for from_cs, to_cs, bins in ((0, 200, 20), (50, 250, 60), (90, 130, 40), (200, 400, 10)):
            with review_server._PEAK_CACHE_LOCK:
                review_server._PEAK_CACHE.clear()
            direct = review_server._read_decoded_peaks(self.flac, from_cs, to_cs, bins, "flac")["peaks"]
            cached = review_peaks.slice_peaks(entry, from_cs, to_cs, bins)
            self.assertEqual(cached["source"], "cache:flac")
            for have, want in zip(cached["peaks"], direct):
                self.assertAlmostEqual(have[0], want[0], delta=.02)
                self.assertAlmostEqual(have[1], want[1], delta=.02)

    def test_long_file_chunks_join_without_gaps(self) -> None:
        long_file = self.root / "long.wav"
        write_tone(long_file, rate=8000, channels=1, tone=(29.9, 30.1), seconds=61.3)
        review_peaks.build_entry(self.cache, long_file, "stem")
        header, table = review_peaks.load_entry(self.cache, long_file)
        self.assertEqual(header["bins"], 6130)
        self.assertTrue((table[2992:3008, 1] > 90).all())  # the tone straddles the chunk border at 30 s
        self.assertTrue((table[:2985] == 0).all() and (table[3015:] == 0).all())

    def test_a_changed_file_is_a_new_entry_and_the_old_one_goes(self) -> None:
        first = review_peaks.build_entry(self.cache, self.flac, "flac")
        stat = self.flac.stat()
        write_tone(self.flac, tone=(2.0, 2.2))
        os.utime(self.flac, ns=(stat.st_atime_ns, stat.st_mtime_ns + 7_000_000))
        self.assertIsNone(review_peaks.load_entry(self.cache, self.flac))  # a stale entry is never served
        second = review_peaks.build_entry(self.cache, self.flac, "flac")
        self.assertNotEqual(first.name, second.name)
        self.assertEqual([item.name for item in self.cache.iterdir()], [second.name])
        _, table = review_peaks.load_entry(self.cache, self.flac)
        self.assertTrue(table[205:215, 1].min() > 90 and table[105:115, 1].max() == 0)

    def test_write_is_atomic(self) -> None:
        target = review_peaks.build_entry(self.cache, self.flac, "flac")
        before = target.read_bytes()
        stat = self.flac.stat()
        write_tone(self.flac, tone=(0.5, 0.7))
        os.utime(self.flac, ns=(stat.st_atime_ns, stat.st_mtime_ns + 9_000_000))
        with mock.patch.object(review_peaks.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                review_peaks.build_entry(self.cache, self.flac, "flac")
        self.assertEqual([item.name for item in self.cache.iterdir()], [target.name])  # no tmp file left, old entry untouched
        self.assertEqual(target.read_bytes(), before)
        # a damaged (truncated) entry is ignored, not served
        new = review_peaks.build_entry(self.cache, self.flac, "flac")
        new.write_bytes(new.read_bytes()[:-10])
        with review_peaks._MEMORY_LOCK:
            review_peaks._MEMORY.clear()
        self.assertIsNone(review_peaks.load_entry(self.cache, self.flac))

    def test_pass_builds_the_best_source_once_and_skips_current_and_failed(self) -> None:
        stem = self.root / "song-stem.wav"
        write_tone(stem, rate=16000, channels=1)
        broken = self.root / "other.flac"
        broken.write_bytes(b"junk")
        songs = [{"ctc_audio_path": str(stem), "audio_path": str(self.flac)}, {"ctc_audio_path": "", "audio_path": str(broken)}, {"ctc_audio_path": "", "audio_path": ""}]
        pre = review_peaks.PeakPrecomputer(fake_store(*songs), self.cache)
        self.assertEqual(pre.run_pass(), 2)  # the stem (not the FLAC behind it) and the junk file, which fails
        self.assertEqual((pre.stats["built"], pre.stats["failed"]), (1, 1))
        self.assertEqual(len(entries(self.cache)), 1)
        self.assertEqual(header_of(entries(self.cache)[0])["source"], "stem")
        self.assertEqual(pre.run_pass(), 0)  # nothing new; the junk file is not retried
        # a stem that cannot be read falls to the FLAC on the next pass
        stem.write_bytes(b"junk")
        other = self.root / "cache2"
        pre2 = review_peaks.PeakPrecomputer(fake_store(songs[0]), other)
        self.assertEqual(pre2.run_pass(), 1)
        self.assertEqual(pre2.run_pass(), 1)
        self.assertEqual(header_of(entries(other)[0])["source"], "flac")

    def test_new_song_and_changed_audio_are_picked_up_by_the_next_pass(self) -> None:
        store = fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)})
        pre = review_peaks.PeakPrecomputer(store, self.cache)
        self.assertEqual(pre.run_pass(), 1)
        second = self.root / "two.flac"
        write_tone(second)
        store.songs = store.songs + [{"ctc_audio_path": "", "audio_path": str(second)}]
        self.assertEqual(pre.run_pass(), 1)
        stat = second.stat()
        write_tone(second, tone=(0.1, 0.2))
        os.utime(second, ns=(stat.st_atime_ns, stat.st_mtime_ns + 3_000_000))
        self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(len(entries(self.cache)), 2)

    def _wait_for(self, count):
        for _ in range(100):
            if len(entries(self.cache)) >= count:
                return
            time.sleep(0.1)

    def test_pass_waits_while_an_export_or_a_request_is_running(self) -> None:
        store = fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}, export_active=True)
        pre = review_peaks.PeakPrecomputer(store, self.cache, interval=0.2).start()
        self.addCleanup(pre.stop)
        time.sleep(1.0)
        self.assertEqual(entries(self.cache) if self.cache.exists() else [], [])  # nothing decoded during the export
        store.export_status = {"active": False}
        self._wait_for(1)
        self.assertEqual(len(entries(self.cache)), 1)
        # a save or page load in flight (the hot-update request counter) holds it too
        busy = {"n": 1}
        other = self.root / "three.flac"
        write_tone(other)
        pre.extra_busy = lambda: busy["n"] > 0
        store.songs = store.songs + [{"ctc_audio_path": "", "audio_path": str(other)}]
        pre.wake.set()
        time.sleep(1.0)
        self.assertEqual(len(entries(self.cache)), 1)
        busy["n"] = 0
        self._wait_for(2)
        self.assertEqual(len(entries(self.cache)), 2)

    @unittest.skipUnless(sys.platform == "win32", "Windows thread priority")
    def test_the_thread_runs_below_normal(self) -> None:
        pre = review_peaks.PeakPrecomputer(fake_store(), self.cache).start()
        self.addCleanup(pre.stop)
        for _ in range(50):
            if pre.priority is not None:
                break
            time.sleep(0.05)
        self.assertEqual(pre.priority, -1)  # THREAD_PRIORITY_BELOW_NORMAL

    def test_requests_are_not_blocked_while_the_worker_is_mid_song(self) -> None:
        held = threading.Event()
        release = threading.Event()
        real = review_peaks.compute_peaks

        def slow(path, busy=None, stop=None):
            held.set()
            release.wait(5)
            return real(path, busy=busy, stop=stop)

        import review_server
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache)
        with mock.patch.object(review_peaks, "compute_peaks", slow):
            pre.start()
            self.addCleanup(pre.stop)
            self.assertTrue(held.wait(3))
            started = time.monotonic()
            self.assertIsNone(review_peaks.cached_window(self.cache, "", str(self.flac), 0, 200, 20))
            payload = review_server._read_song_peaks("", str(self.flac), 0, 200, 20)  # the fallback decode answers at once
            self.assertEqual(payload["source"], "flac")
            self.assertLess(time.monotonic() - started, 2.0)
            release.set()
            self._wait_for(1)
        self.assertEqual(review_peaks.cached_window(self.cache, "", str(self.flac), 0, 200, 20)["source"], "cache:flac")

    def test_cache_dir_defaults_next_to_the_install_and_is_ignored_by_git(self) -> None:
        import runtime_paths
        with mock.patch.dict(os.environ, {"LRC_PEAKS_CACHE_DIR": ""}):
            self.assertEqual(runtime_paths.peaks_cache_dir(), runtime_paths.project_root() / "review_peaks_cache")
        with mock.patch.dict(os.environ, {"LRC_PEAKS_CACHE_DIR": str(self.cache)}):
            self.assertEqual(runtime_paths.peaks_cache_dir(), self.cache.resolve())
        ignore = (runtime_paths.project_root() / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("review_peaks_cache/", ignore)


if __name__ == "__main__":
    unittest.main()
