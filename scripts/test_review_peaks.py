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


def numpy_equal(left, right):
    import numpy
    return bool(numpy.array_equal(left, right))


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

    def test_no_audio_handle_is_held_while_busy_and_the_cache_still_equals_a_direct_decode(self) -> None:
        import numpy
        import shutil
        write_tone(self.flac, rate=8000, seconds=4.5)
        direct = review_peaks.compute_peaks(self.flac)
        calls = []
        replaced = []

        def busy():
            calls.append(1)
            n = len(calls)
            if n == 2:
                return True  # the chunk check: busy, so the file is closed
            if n == 3:
                # inside the wait loop: the audio file must be free to replace and delete (a held handle fails on Windows)
                swap = self.root / "swap.flac"
                shutil.copyfile(self.flac, swap)
                os.replace(swap, self.flac)
                spare = self.root / "spare.flac"
                shutil.copyfile(self.flac, spare)
                spare.unlink()
                replaced.append(True)
                return True
            return False

        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1), mock.patch.object(review_peaks, "_BUSY_NAP", 0.01):
            rate, frames, peaks = review_peaks.compute_peaks(self.flac, busy=busy)
        self.assertEqual(replaced, [True])
        self.assertEqual((rate, frames), (direct[0], direct[1]))
        self.assertTrue(numpy.array_equal(peaks, direct[2]))  # pause, reopen and seek lose and repeat nothing
        self.assertGreater(len(calls), 4)

    def test_a_request_decode_waits_for_at_most_one_background_chunk(self) -> None:
        import review_server
        write_tone(self.flac, rate=8000, seconds=4.0)
        # a chunk read holds the lock: the request waits for it and then answers (it is not a lock held for the whole song)
        hold = threading.Event()
        taken = threading.Event()

        def chunk():
            with review_peaks.DECODE_LOCK:
                taken.set()
                hold.wait(5)

        worker = threading.Thread(target=chunk)
        worker.start()
        self.assertTrue(taken.wait(3))
        answered = []
        request = threading.Thread(target=lambda: answered.append(review_server._read_song_peaks("", str(self.flac), 0, 200, 20)))
        request.start()
        request.join(0.5)
        self.assertTrue(request.is_alive(), "the request decode must wait for the chunk in progress")
        hold.set()
        request.join(5)
        worker.join(5)
        self.assertEqual(len(answered), 1)
        self.assertEqual(answered[0]["source"], "flac")
        # the background pass releases the lock between chunks: while it runs through a whole song, every request is served
        review_server._PEAK_CACHE.clear()
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1):
            pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache).start()
            self.addCleanup(pre.stop)
            worst = 0.0
            for index in range(20):
                started = time.monotonic()
                review_server._read_song_peaks("", str(self.flac), index, index + 100, 20)
                worst = max(worst, time.monotonic() - started)
            self._wait_for(1)
        self.assertLess(worst, 2.0)

    def test_hot_update_rebind_keeps_the_peaks_precomputer(self) -> None:
        import review_hot_update
        import review_server
        server = review_server.bind_server(0)
        sentinel = object()
        server.peaks = sentinel
        server.store = "store"
        updater = review_hot_update.HotUpdater(server, start=False)
        server.server_close()  # the old server freed its port, then the replacement failed
        fresh = updater._rebind()
        self.addCleanup(fresh.server_close)
        self.assertIs(fresh.peaks, sentinel)
        self.assertEqual(fresh.store, "store")

    def test_an_unwritable_cache_folder_stops_the_pass_before_any_decode(self) -> None:
        stem = self.root / "stem.wav"
        write_tone(stem)
        lines = []
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": str(stem), "audio_path": str(self.flac)}), self.cache, log=lines.append)
        real = review_peaks.compute_peaks
        decoded = []
        with mock.patch.object(review_peaks, "compute_peaks", lambda *a, **k: decoded.append(a) or real(*a, **k)):
            with mock.patch("pathlib.Path.mkdir", side_effect=PermissionError("read-only")):
                self.assertEqual(pre.run_pass(), 0)
                self.assertEqual(pre.run_pass(), 0)  # backing off: nothing is tried, nothing is logged again
            self.assertEqual(decoded, [])
            self.assertEqual(pre.failed, set())  # not the audio's fault
            self.assertEqual(pre.stats["failed"], 0)
            self.assertEqual(len([line for line in lines if "cannot write" in line]), 1)
            self.assertGreater(pre.backoff_until, time.monotonic() + 500)
            pre.backoff_until = 0.0  # the retry after the back-off, folder fine again
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(len(entries(self.cache)), 1)
        self.assertEqual(header_of(entries(self.cache)[0])["source"], "stem")

    def test_a_failing_rename_is_also_caught_before_decoding_and_never_marks_the_audio_failed(self) -> None:
        lines = []
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache, log=lines.append)
        with mock.patch.object(review_peaks, "compute_peaks", side_effect=AssertionError("decoded")):
            with mock.patch.object(review_peaks.os, "replace", side_effect=OSError("disk full")):
                self.assertEqual(pre.run_pass(), 0)
        self.assertEqual(pre.failed, set())
        self.assertEqual(len(lines), 1)
        self.assertEqual([item.name for item in self.cache.iterdir()], [])  # the probe left nothing behind
        # a write error after the decode (disk filled up meanwhile) is the same: no `failed`, no next candidate
        pre.backoff_until = 0.0
        real_atomic = review_peaks._atomic_write
        with mock.patch.object(review_peaks, "_atomic_write", side_effect=OSError("disk full")):
            self.assertEqual(pre.run_pass(), 0)
        self.assertEqual(pre.failed, set())
        self.assertGreater(pre.backoff_until, 0.0)
        self.assertIs(review_peaks._atomic_write, real_atomic)

    def test_nothing_holds_the_audio_file_between_chunks_and_the_cache_still_equals_a_direct_decode(self) -> None:
        import numpy
        import shutil
        write_tone(self.flac, rate=8000, seconds=4.5)
        direct = review_peaks.compute_peaks(self.flac)
        replaced = []

        def busy():
            # called at the start of every chunk, never while a handle is open: replace and delete must succeed (they fail on Windows otherwise)
            swap = self.root / "swap.flac"
            shutil.copyfile(self.flac, swap)
            os.replace(swap, self.flac)
            spare = self.root / "spare.flac"
            shutil.copyfile(self.flac, spare)
            spare.unlink()
            replaced.append(True)
            return False

        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1):
            rate, frames, peaks = review_peaks.compute_peaks(self.flac, busy=busy)
        self.assertGreaterEqual(len(replaced), 5)  # one check per 1 s chunk of 4.5 s
        self.assertEqual((rate, frames), (direct[0], direct[1]))
        self.assertTrue(numpy.array_equal(peaks, direct[2]))

    def _failing_reopen(self, error, at=3):
        import soundfile
        real = soundfile.SoundFile
        opens = []

        def flaky(*args, **kwargs):
            opens.append(1)
            if len(opens) == at:  # open 1 reads the header, 2 is chunk 0, 3 is the reopen for chunk 1
                raise error
            return real(*args, **kwargs)

        return mock.patch.object(soundfile, "SoundFile", flaky)

    def test_a_transient_reopen_error_never_marks_a_healthy_file_failed_and_a_later_pass_builds_it(self) -> None:
        write_tone(self.flac, rate=8000, seconds=4.5)
        direct = review_peaks.compute_peaks(self.flac)
        lines = []
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache, log=lines.append)
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1), self._failing_reopen(RuntimeError("sharing violation")):
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(pre.failed, set())
        self.assertEqual((pre.stats["failed"], pre.stats["transient"]), (0, 1))
        self.assertEqual(len(pre.retry_at), 1)
        self.assertGreater(min(pre.retry_at.values()), time.monotonic() + 500)
        self.assertEqual(entries(self.cache), [])
        self.assertEqual(len([line for line in lines if "retrying" in line]), 1)
        self.assertEqual(pre.run_pass(), 0)  # waiting for its retry time: no storm
        for key in pre.retry_at:
            pre.retry_at[key] = 0.0  # the retry time has come
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1):
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(pre.stats["built"], 1)
        import numpy
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1):
            entry = review_peaks.load_entry(self.cache, self.flac)
        self.assertIsNotNone(entry)
        self.assertEqual(int(entry[0]["bins"]), direct[2].shape[0] // 2)
        self.assertTrue(numpy.array_equal(entry[1].reshape(-1), direct[2]))

    def test_a_failing_chunk_zero_reopen_is_transient_too(self) -> None:
        # open 1 (the header) worked, so open 2 (chunk 0, position 0) failing is a reopen failure, not a decode error
        write_tone(self.flac, rate=8000, seconds=4.5)
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache)
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1), self._failing_reopen(RuntimeError("sharing violation"), at=2):
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(pre.failed, set())
        self.assertEqual((pre.stats["failed"], pre.stats["transient"]), (0, 1))
        self.assertEqual(len(pre.retry_at), 1)
        pre.retry_at.clear()
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1):
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(pre.stats["built"], 1)
        # a failure of the very first open (the header) is still a decode error
        broken = self.root / "broken.flac"
        broken.write_bytes(b"not audio at all" * 40)
        with self.assertRaises(ValueError):
            review_peaks.compute_peaks(broken)

    def test_libsndfile_system_error_is_transient_and_other_codes_stay_permanent(self) -> None:
        import soundfile
        write_tone(self.flac, rate=8000, seconds=4.5)
        for code, transient in ((2, True), (158, False)):
            with self.subTest(code=code):
                pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache)
                error = soundfile.LibsndfileError(code, "Error reading audio file")
                self.assertEqual(error.code, code)
                with mock.patch.object(review_peaks, "read_window", side_effect=error):
                    self.assertEqual(pre.run_pass(), 1)
                self.assertEqual((len(pre.failed), pre.stats["failed"], pre.stats["transient"]), (0, 0, 1) if transient else (1, 1, 0))
                self.assertEqual(len(pre.retry_at), 1 if transient else 0)
                self.assertEqual(entries(self.cache), [])
        with mock.patch.object(soundfile, "SoundFile", side_effect=soundfile.LibsndfileError(2, "System error")):
            with self.assertRaises(OSError):  # the very first open failing with SFE_SYSTEM is the OS too
                review_peaks.compute_peaks(self.flac)

    def test_a_format_that_cannot_seek_is_read_sequentially_and_still_cached(self) -> None:
        import numpy
        import soundfile
        gsm = self.root / "gsm.wav"
        times = numpy.arange(int(8000 * 70)) / 8000
        tone = numpy.where((times >= 40.0) & (times < 41.0), 0.6, 0.0).astype("float32")  # past the first 30 s chunk
        soundfile.write(str(gsm), tone, 8000, subtype="GSM610", format="WAV")
        with soundfile.SoundFile(str(gsm)) as handle:
            with self.assertRaises(soundfile.LibsndfileError) as caught:
                handle.seek(8000)
            self.assertNotEqual(caught.exception.code, 2)  # a format property, not an OS error
        rate, frames, peaks = review_peaks.compute_peaks(gsm)
        self.assertEqual(rate, 8000)
        loud = peaks[1::2]
        self.assertGreater(int(loud[40 * review_peaks.BINS_PER_SECOND + 5]), 40)
        self.assertLess(int(loud[10 * review_peaks.BINS_PER_SECOND]), 10)
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(gsm)}), self.cache)
        pre.run_pass()
        self.assertEqual((len(pre.failed), len(pre.retry_at), pre.stats["built"]), (0, 0, 1))
        self.assertEqual(len(entries(self.cache)), 1)

    def _gsm(self, minutes, name="long_gsm.wav"):
        import numpy
        import soundfile
        gsm = self.root / name
        rng = numpy.random.default_rng(3)
        seconds = int(minutes * 60)
        tone = (rng.random(8000 * seconds) * 0.1).astype("float32")
        tone[8000 * (seconds - 20):8000 * (seconds - 19)] = 0.6 * numpy.sin(numpy.arange(8000) * 2 * numpy.pi * 300 / 8000)  # one loud second, 20 s before the end
        soundfile.write(str(gsm), tone, 8000, subtype="GSM610", format="WAV")
        return gsm

    def test_an_unseekable_file_is_one_sequential_pass_with_bounded_lock_holds(self) -> None:
        import soundfile
        gsm = self._gsm(20)
        opens = []
        real = soundfile.SoundFile

        def counting(*args, **kwargs):
            opens.append(1)
            return real(*args, **kwargs)

        holds = []

        class TimedLock:
            def __init__(self):
                self.inner = threading.Lock()

            def __enter__(self):
                self.inner.acquire()
                self.t0 = time.monotonic()

            def __exit__(self, *exc):
                holds.append(time.monotonic() - self.t0)
                self.inner.release()

        started = time.monotonic()
        with real(str(gsm)) as handle:
            handle.read(8000 * 20 * 60, dtype="float32")
        one_pass = time.monotonic() - started
        started = time.monotonic()
        with mock.patch.object(soundfile, "SoundFile", counting), mock.patch.object(review_peaks, "DECODE_LOCK", TimedLock()):
            rate, frames, peaks = review_peaks.compute_peaks(gsm)
        took = time.monotonic() - started
        self.assertEqual(len(opens), 2)  # one probe + one sequential handle; the old per-chunk reopen made 40+
        self.assertEqual(len(holds), 40)  # 20 min in 30 s blocks, the lock taken per block
        self.assertLess(max(holds), 0.5)
        self.assertLess(took, one_pass * 8 + 1.0)  # linear: the quadratic pass of 40 chunks costs about 20 one-pass decodes
        loud = peaks[1::2]
        self.assertGreater(int(loud[(20 * 60 - 20) * review_peaks.BINS_PER_SECOND + 50]), 40)

    def test_an_unseekable_pass_polls_busy_between_blocks_and_restarts_without_a_handle_while_busy(self) -> None:
        import soundfile
        gsm = self._gsm(3)
        expected = review_peaks.compute_peaks(gsm)[2]
        real = soundfile.SoundFile
        live = []

        class Tracked(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                live.append(self)

        polls = {"n": 0}
        seen_open_while_busy = []

        def busy():
            polls["n"] += 1
            if 3 <= polls["n"] <= 5:  # busy from the middle of the file: three consecutive polls (one poll per block)
                seen_open_while_busy.append(sum(1 for item in live if not item.closed))
                return True
            return False

        with mock.patch.object(soundfile, "SoundFile", Tracked):
            peaks = review_peaks.compute_peaks(gsm, busy=busy)[2]
        self.assertTrue(seen_open_while_busy)
        self.assertEqual(seen_open_while_busy[0], 1)  # the poll that fires sees the one handle ...
        self.assertEqual(seen_open_while_busy[1:], [0] * (len(seen_open_while_busy) - 1))  # ... and it is closed before waiting
        self.assertTrue(numpy_equal(peaks, expected))  # restarted from frame 0: nothing lost or repeated
        self.assertGreaterEqual(len(live), 3)  # probe, first sequential handle, restarted one

    def test_an_intermittently_busy_20_minute_unseekable_pass_completes_and_equals_an_unbothered_one(self) -> None:
        import random
        import soundfile
        gsm = self._gsm(20)
        expected = review_peaks.compute_peaks(gsm)[2]
        rng = random.Random(7)
        polls = {"true": 0}

        def busy():
            hit = rng.random() < 0.1  # a user scrubbing: busy at about one block boundary in ten
            polls["true"] += int(hit)
            return hit

        real = soundfile.SoundFile
        opens = []

        def counting(*args, **kwargs):
            opens.append(1)
            return real(*args, **kwargs)

        with mock.patch.object(soundfile, "SoundFile", counting), mock.patch.object(review_peaks, "_BUSY_NAP", 0.0):
            peaks = review_peaks.compute_peaks(gsm, busy=busy)[2]
        self.assertGreater(polls["true"], 0)
        self.assertTrue(numpy_equal(peaks, expected))
        self.assertLessEqual(len(opens), 2 + review_peaks._MAX_RESTARTS)  # probe + first handle + at most the allowed reopens

    def test_a_pass_that_is_interrupted_over_and_over_gives_up_as_transient_with_no_handle_left(self) -> None:
        import soundfile
        gsm = self._gsm(6)  # 12 blocks, busy after every one: more interruptions than _MAX_RESTARTS
        real = soundfile.SoundFile
        live = []

        class Tracked(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                live.append(self)

        calls = {"n": 0}

        def busy():
            calls["n"] += 1
            return calls["n"] > 2 and any(not item.closed for item in live)  # busy at every block boundary while the pass holds its handle

        with mock.patch.object(soundfile, "SoundFile", Tracked), mock.patch.object(review_peaks, "_BUSY_NAP", 0.0):
            with self.assertRaises(OSError):
                review_peaks.compute_peaks(gsm, busy=busy)
        self.assertTrue(all(item.closed for item in live))

    def test_a_peaks_request_is_not_in_flight_for_the_pause_but_other_requests_are(self) -> None:
        import http.client
        import review_hot_update
        import review_server
        server = review_server.bind_server(0)
        server.hot = review_hot_update.HotUpdater(server, start=False)
        seen = {}

        def record(handler, *args, **kwargs):
            seen[handler.path] = server.hot.inflight
            handler.send_response(204)
            handler.send_header("Content-Length", "0")
            handler.end_headers()

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with mock.patch.object(review_server.ReviewHandler, "do_GET", record):
            for path in ("/api/song/3/peaks?from=0&to=100&bins=10", "/api/song/3/other", "/audio/3/flac"):
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                conn.request("GET", path)
                conn.getresponse().read()
                conn.close()
        self.assertEqual(seen["/api/song/3/peaks?from=0&to=100&bins=10"], 0)
        self.assertEqual(seen["/audio/3/flac"], 0)
        self.assertEqual(seen["/api/song/3/other"], 1)  # every other heavy request still holds the pass back

    def test_read_window_refuses_an_unseekable_handle_that_was_already_read(self) -> None:
        import soundfile
        gsm = self._gsm(1, "short_gsm.wav")
        with soundfile.SoundFile(str(gsm)) as handle:
            first = review_peaks.read_window(handle, 0, 8000)
            self.assertEqual(first.shape[0], 8000)
            with self.assertRaises(ValueError):
                review_peaks.read_window(handle, 16000, 8000)  # would otherwise return frames 8000.. as if they were 16000..
        with soundfile.SoundFile(str(gsm)) as handle:
            with self.assertRaises(review_peaks.UnseekableTooFar):
                review_peaks.read_window(handle, 40 * 8000, 8000, skip_cap=30 * 8000)
            self.assertEqual(review_peaks.read_window(handle, 8000, 8000, skip_cap=30 * 8000).shape[0], 8000)  # still unread

    def test_a_request_far_into_an_unseekable_stem_falls_through_to_the_flac_or_415_quickly(self) -> None:
        import review_server
        gsm = self._gsm(20)
        write_tone(self.flac, rate=8000, seconds=4.0)
        far = 19 * 60 * 100
        started = time.monotonic()
        with mock.patch.object(review_server.review_peaks, "read_window", wraps=review_peaks.read_window) as spy:
            payload = review_server._read_song_peaks(str(gsm), str(self.flac), far, far + 200, 20)
            self.assertEqual(payload["source"], "flac")
            with self.assertRaises(ValueError):
                review_server._read_song_peaks(str(gsm), "", far, far + 200, 20)  # nothing to fall through to: a 415, not a decode
        self.assertLess(time.monotonic() - started, 1.0)
        near = review_server._read_song_peaks(str(gsm), "", 1000, 1200, 20)  # 10 s in is within the cap and still answered
        self.assertEqual(near["source"], "stem")

    def test_an_os_level_open_refusal_is_transient_too(self) -> None:
        import builtins
        real_open = builtins.open
        target = os.path.normcase(os.path.realpath(str(self.flac)))

        def refusing(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)) and os.path.normcase(os.path.realpath(str(file))) == target:
                raise PermissionError(13, "The process cannot access the file because it is being used by another process")
            return real_open(file, *args, **kwargs)

        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(self.flac)}), self.cache)
        with mock.patch("builtins.open", refusing):
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(pre.failed, set())
        self.assertEqual(pre.stats["transient"], 1)
        self.assertEqual(pre.run_pass(), 0)
        pre.retry_at.clear()
        self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(pre.stats["built"], 1)

    def test_a_corrupt_file_stays_failed_without_a_retry_storm_until_it_changes(self) -> None:
        broken = self.root / "broken.flac"
        broken.write_bytes(b"this is not audio at all")
        pre = review_peaks.PeakPrecomputer(fake_store({"ctc_audio_path": "", "audio_path": str(broken)}), self.cache)
        real = review_peaks.compute_peaks
        tries = []
        with mock.patch.object(review_peaks, "compute_peaks", lambda *a, **k: tries.append(1) or real(*a, **k)):
            self.assertEqual(pre.run_pass(), 1)
            for _ in range(3):
                self.assertEqual(pre.run_pass(), 0)
            self.assertEqual(len(tries), 1)
            self.assertEqual((pre.stats["failed"], pre.stats["transient"], len(pre.failed), pre.retry_at), (1, 0, 1, {}))
            write_tone(broken)  # a changed file (new size and mtime) is a new key and gets its try
            self.assertEqual(pre.run_pass(), 1)
        self.assertEqual(len(tries), 2)
        self.assertEqual(len(entries(self.cache)), 1)

    def test_start_removes_only_its_own_stale_tmp_files_in_the_cache_folder(self) -> None:
        self.cache.mkdir()
        outside = self.root / "other"
        outside.mkdir()
        old_time = time.time() - 600
        stale = self.cache / "abc_1_2.pk.123.456.tmp"
        fresh = self.cache / "def_1_2.pk.123.456.tmp"
        other_tmp = self.cache / "notes.tmp"
        entry = self.cache / "abc_1_2.pk"
        outside_tmp = outside / "abc_1_2.pk.123.456.tmp"
        for item in (stale, fresh, other_tmp, entry, outside_tmp):
            item.write_bytes(b"x")
        for item in (stale, other_tmp, entry, outside_tmp):
            os.utime(item, (old_time, old_time))
        pre = review_peaks.PeakPrecomputer(fake_store(), self.cache, interval=0.2).start()
        self.addCleanup(pre.stop)
        self.assertTrue(pre.idle.wait(3))
        self.assertFalse(stale.exists())
        for kept in (fresh, other_tmp, entry, outside_tmp):
            self.assertTrue(kept.exists(), kept.name)

    def _lossy_file(self, name, **kwargs):
        import numpy
        import soundfile
        rate = kwargs.get("rate", 44100)
        times = numpy.arange(rate * 65) / rate
        data = (0.5 * numpy.sin(2 * numpy.pi * 440 * times)).astype("float32")
        path = self.root / name
        soundfile.write(str(path), data, rate, format=kwargs["format"], subtype=kwargs.get("subtype"))
        return path

    def _one_pass_bins(self, path, from_cs, to_cs, bins):
        import soundfile
        data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)  # one sequential decode, no seek anywhere
        samples = data.mean(axis=1)
        start, end = from_cs * rate // 100, to_cs * rate // 100
        total = end - start
        out = []
        for index in range(bins):
            part = samples[start + (total * index) // bins:start + (total * (index + 1)) // bins]
            out.append([round(float(part.min()), 3), round(float(part.max()), 3)])
        return out

    def _assert_lossy_exact(self, path):
        import numpy
        import review_server
        # cache: 65 s in 30 s chunks (every border is a reopen + seek) against one sequential decode in a single chunk
        with mock.patch.object(review_peaks, "_CHUNK_SECONDS", 1000):
            _, _, whole = review_peaks.compute_peaks(path)
        rate, frames, chunked = review_peaks.compute_peaks(path)
        self.assertEqual(whole.shape, chunked.shape)
        self.assertLessEqual(int(numpy.abs(whole.astype("int16") - chunked.astype("int16")).max()), 1, "chunked cache equals the one-pass decode")
        for border in (3000, 6000):  # the 30 s and 60 s chunk borders: no priming silence
            self.assertTrue((chunked[(border - 2) * 2 + 1:(border + 2) * 2:2] > 55).all(), border)
        # window requests: bin 0 of the window and a window across a border
        for from_cs, to_cs, bins in ((2000, 2200, 20), (2900, 3100, 40), (5500, 6500, 50), (0, 200, 20)):
            with review_server._PEAK_CACHE_LOCK:
                review_server._PEAK_CACHE.clear()
            direct = review_server._read_decoded_peaks(path, from_cs, to_cs, bins, "x")["peaks"]
            for have, want in zip(direct, self._one_pass_bins(path, from_cs, to_cs, bins)):
                self.assertAlmostEqual(have[0], want[0], delta=.01, msg=str((path.name, from_cs)))
                self.assertAlmostEqual(have[1], want[1], delta=.01, msg=str((path.name, from_cs)))
        return rate

    def test_mp3_chunk_borders_and_window_requests_equal_a_one_pass_decode(self) -> None:
        mp3 = self._lossy_file("tone.mp3", format="MP3")
        self.assertEqual(self._assert_lossy_exact(mp3), 44100)

    def test_without_the_preroll_an_mp3_seek_does_show_priming_silence(self) -> None:
        # guards the premise: if libsndfile ever stops zero-filling after an MPEG seek this test says the pre-roll can go
        import soundfile
        mp3 = self._lossy_file("tone2.mp3", format="MP3")
        with soundfile.SoundFile(str(mp3)) as handle:
            handle.seek(30 * 44100)
            raw = handle.read(44100, dtype="float32")
        self.assertLess(float(abs(raw[:1000]).max()), 1e-4)
        with soundfile.SoundFile(str(mp3)) as handle:
            self.assertGreater(review_peaks.seek_preroll(handle, 30 * 44100), 4000)
            self.assertGreater(float(abs(review_peaks.read_window(handle, 30 * 44100, 1000)).max()), .3)
        with soundfile.SoundFile(str(self.flac)) as handle:
            self.assertEqual(review_peaks.seek_preroll(handle, 44100), 0)  # sample-exact formats are not given one

    def test_opus_stays_exact_with_the_same_paths(self) -> None:
        opus = self._lossy_file("tone.opus", format="OGG", subtype="OPUS", rate=48000)
        self.assertEqual(self._assert_lossy_exact(opus), 48000)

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
