import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import runtime_paths


def _tone(seconds: float = 3.0, rate: int = 16000) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (np.sin(2 * np.pi * 440 * t) * 12000).astype("int16")


class TolerantDecodeTest(unittest.TestCase):
    def setUp(self):
        runtime_paths._TOLERANT_CACHE.clear()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.samples = _tone()
        self.good = self.dir / "good.flac"
        sf.write(self.good, self.samples, 16000, subtype="PCM_16")
        raw = self.good.read_bytes()
        offset, total = runtime_paths._flac_layout(self.good)
        self.assertEqual(total, len(self.samples))
        junk = random.Random(1).randbytes(1_400_000)  # old-cover residue after the metadata chain
        self.bad = self.dir / "bad.flac"
        self.bad.write_bytes(raw[:offset] + junk + raw[offset:])

    def _junk_flac(self, name: str, subtype: str, rate: int, channels: int, seconds: float = 2.0):
        rng = np.random.default_rng(7)
        frames = int(rate * seconds)
        t = np.arange(frames) / rate
        wave = np.stack([np.sin(2 * np.pi * (220 + 110 * c) * t) for c in range(channels)], axis=1)
        if subtype == "PCM_24":  # low 8 bits of the 24-bit values are used too
            data = (wave * 6_000_000).astype("int32") + rng.integers(-200, 200, wave.shape, dtype="int32")
            data = data << 8
        else:
            data = ((wave * 12000).astype("int32") + rng.integers(-50, 50, wave.shape, dtype="int32")) << 16
        clean = self.dir / f"{name}_clean.flac"
        sf.write(clean, data, rate, subtype=subtype, format="FLAC")
        raw = clean.read_bytes()
        offset, total = runtime_paths._flac_layout(clean)
        self.assertEqual(total, frames)
        bad = self.dir / f"{name}_bad.flac"
        bad.write_bytes(raw[:offset] + random.Random(2).randbytes(1_400_000) + raw[offset:])
        return clean, bad, frames

    def _assert_exact_fallback(self, subtype: str, rate: int, channels: int):
        clean, bad, frames = self._junk_flac(f"{subtype}_{rate}_{channels}", subtype, rate, channels)
        self.assertFalse(runtime_paths._ffmpeg_decodes(bad))
        wav = runtime_paths.tolerant_decode_source(bad, self.dir / "work")
        self.assertNotEqual(wav, bad)
        self.assertEqual(wav.suffix, ".wav")
        info = sf.info(str(wav))
        self.assertEqual((info.frames, info.channels, info.samplerate, info.subtype),
                         (frames, channels, rate, subtype))
        want, _ = sf.read(clean, dtype="int32", always_2d=True)
        got, _ = sf.read(wav, dtype="int32", always_2d=True)
        self.assertEqual(got.shape, (frames, channels))
        self.assertTrue(np.array_equal(got, want))
        self.assertTrue(runtime_paths._ffmpeg_decodes(wav))

    def test_junk_flac_24bit_stereo_44k_fallback_is_exact(self):
        self._assert_exact_fallback("PCM_24", 44100, 2)

    def test_junk_flac_16bit_stereo_44k_fallback_is_exact(self):
        self._assert_exact_fallback("PCM_16", 44100, 2)

    def test_clean_flac_is_returned_unchanged_without_ffmpeg(self):
        with mock.patch.object(runtime_paths, "_ffmpeg_decodes") as probe:
            self.assertEqual(runtime_paths.tolerant_decode_source(self.good, self.dir), self.good)
        probe.assert_not_called()

    def test_non_flac_is_returned_unchanged(self):
        mp3 = self.dir / "song.mp3"
        mp3.write_bytes(b"\x00" * 16)
        with mock.patch.object(runtime_paths, "_ffmpeg_decodes") as probe:
            self.assertEqual(runtime_paths.tolerant_decode_source(mp3, self.dir), mp3)
        probe.assert_not_called()

    def test_flac_that_ffmpeg_reads_is_returned_unchanged(self):
        self.assertFalse(runtime_paths._flac_chain_clean(self.bad))
        with mock.patch.object(runtime_paths, "_ffmpeg_decodes", return_value=True):
            self.assertEqual(runtime_paths.tolerant_decode_source(self.bad, self.dir), self.bad)

    def test_ffmpeg_cannot_read_the_junk_flac_but_fallback_wav_is_exact(self):
        self.assertFalse(runtime_paths._ffmpeg_decodes(self.bad))
        before = self.bad.read_bytes()
        wav = runtime_paths.tolerant_decode_source(self.bad, self.dir / "work")
        self.assertNotEqual(wav, self.bad)
        self.assertEqual(wav.suffix, ".wav")
        self.assertEqual(wav.parent, self.dir / "work")
        data, rate = sf.read(wav, dtype="int16")
        self.assertEqual(rate, 16000)
        self.assertEqual(len(data), len(self.samples))
        self.assertTrue(np.array_equal(data, self.samples))
        self.assertTrue(runtime_paths._ffmpeg_decodes(wav))
        self.assertEqual(self.bad.read_bytes(), before)

    def test_verdict_is_cached_per_path_mtime_size(self):
        first = runtime_paths.tolerant_decode_source(self.bad, self.dir)
        with mock.patch.object(runtime_paths, "_ffmpeg_decodes") as probe, \
                mock.patch.object(runtime_paths, "_sndfile_to_wav") as decode:
            self.assertEqual(runtime_paths.tolerant_decode_source(self.bad, self.dir), first)
        probe.assert_not_called()
        decode.assert_not_called()

    def test_frame_count_mismatch_keeps_the_original_path(self):
        with mock.patch.object(runtime_paths, "_flac_layout", return_value=(86, len(self.samples) + 1)), \
                mock.patch.object(runtime_paths, "_flac_chain_clean", return_value=False), \
                mock.patch.object(runtime_paths, "_ffmpeg_decodes", return_value=False):
            self.assertEqual(runtime_paths.tolerant_decode_source(self.good, self.dir), self.good)

    def test_unknown_streaminfo_total_keeps_the_original_path(self):
        raw = bytearray(self.bad.read_bytes())
        field = int.from_bytes(raw[18:26], "big") & ~0xFFFFFFFFF  # total samples -> 0 (unknown)
        raw[18:26] = field.to_bytes(8, "big")
        unknown = self.dir / "unknown.flac"
        unknown.write_bytes(bytes(raw))
        self.assertEqual(runtime_paths._flac_layout(unknown)[1], 0)
        self.assertEqual(runtime_paths.tolerant_decode_source(unknown, self.dir), unknown)
        with mock.patch.object(runtime_paths, "_flac_layout", return_value=None), \
                mock.patch.object(runtime_paths, "_flac_chain_clean", return_value=False), \
                mock.patch.object(runtime_paths, "_ffmpeg_decodes", return_value=False):
            self.assertEqual(runtime_paths.tolerant_decode_source(self.good, self.dir), self.good)

    def test_id3v24_footer_is_skipped_by_the_layout_parser(self):
        body = self.good.read_bytes()
        plain = runtime_paths._flac_layout(self.good)
        pad = bytes(100)
        for flags, footer in ((0x00, b""), (0x10, b"3DI" + bytes(7))):
            tag = b"ID3" + bytes([4, 0, flags]) + (100).to_bytes(4, "big") + pad + footer
            tagged = self.dir / f"id3_{flags}.flac"
            tagged.write_bytes(tag + body)
            self.assertEqual(runtime_paths._flac_layout(tagged), (plain[0] + len(tag), plain[1]))

    def test_japanese_ctc_decode_uses_fallback(self):
        import japanese_ctc_align as jactc

        audio = jactc.decode_audio(self.bad)
        self.assertEqual(audio.shape[-1], len(self.samples))

    def test_audio_features_decode_audio_uses_fallback_and_keeps_cache_identity(self):
        import audio_features

        audio = audio_features.decode_audio(self.bad)
        self.assertEqual(audio.size, len(self.samples))
        self.assertAlmostEqual(float(np.abs(audio).max()), 12000 / 32768.0, delta=0.01)
        staged = audio_features._stage_demucs_input(self.bad, self.dir, "tag")
        self.assertEqual(staged.suffix, ".wav")
        self.assertEqual(sf.info(str(staged)).frames, len(self.samples))
        clean = audio_features._stage_demucs_input(self.good, self.dir, "clean")
        self.assertEqual(clean.suffix, ".flac")
        self.assertEqual(clean.read_bytes(), self.good.read_bytes())

    def test_vocal_cache_key_comes_from_the_original_bytes_and_is_stable(self):
        import hashlib
        import json
        import types

        import audio_features

        revision = "rev-test"
        original_sha = hashlib.sha256(self.bad.read_bytes()).hexdigest()
        expected = hashlib.sha256(json.dumps(
            {"source_audio_sha256": original_sha, "separator_revision": revision},
            ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        cache_root = self.dir / "vcache"
        seen = []

        real_run = subprocess.run

        def fake_run(cmd, **kwargs):
            if "demucs" not in cmd:  # the ffmpeg probe runs for real
                return real_run(cmd, **kwargs)
            staged = Path(cmd[-1])
            seen.append((staged.suffix, sf.info(str(staged)).frames, staged.parent.parent.name))
            return types.SimpleNamespace(returncode=1, stdout="", stderr="stop")

        args = types.SimpleNamespace(vocal_ctc=True)
        keys = []
        for _ in range(2):
            runtime_paths._TOLERANT_CACHE.clear()
            with mock.patch.object(audio_features, "DEFAULT_VOCAL_CACHE_DIR", cache_root), \
                    mock.patch.object(audio_features, "default_ctc_python", return_value=Path(__file__)), \
                    mock.patch.object(audio_features, "_demucs_separator_identity", return_value=("v", revision)), \
                    mock.patch.object(audio_features, "gpu_compute_phase", mock.MagicMock()), \
                    mock.patch.object(audio_features, "demucs_cache_key_lock", mock.MagicMock()), \
                    mock.patch.object(audio_features.subprocess, "run", side_effect=fake_run):
                audio_features.prepare_vocal_ctc_audio(self.bad, args)
            keys.append(seen[-1][2])
        self.assertEqual(seen[0][0], ".wav")  # demucs really got the fallback WAV
        self.assertEqual(seen[0][1], len(self.samples))
        self.assertEqual(keys, [expected, expected])  # key = original file bytes, not the staged WAV

    def test_default_fallback_folder_sits_under_one_parent_named_by_pid(self):
        with mock.patch.object(runtime_paths, "_TOLERANT_DIR", []), \
                mock.patch("tempfile.gettempdir", return_value=str(self.dir)), \
                mock.patch("atexit.register"):
            wav = runtime_paths.tolerant_decode_source(self.bad)
        parent = self.dir / "lrc-tolerant-decode"
        self.assertEqual(wav.parent.parent, parent)
        self.assertRegex(wav.parent.name, rf"^{os.getpid()}-[0-9a-f]{{8}}$")

    def test_sweep_removes_dead_pid_and_old_folders_only(self):
        import os
        import time

        parent = self.dir / "lrc-tolerant-decode"
        dead = parent / "999999-aaaa"
        live = parent / f"{os.getpid() + 0}-bbbb"
        other_live = parent / f"{os.getppid()}-cccc"
        old = parent / f"{os.getppid()}-dddd"
        stray = parent / "not-a-work-folder"
        for folder in (dead, live, other_live, old, stray):
            folder.mkdir(parents=True)
            (folder / "tolerant_x.wav").write_bytes(b"x")
        outside = self.dir / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("k")
        stamp = time.time() - 25 * 3600
        os.utime(old, (stamp, stamp))
        with mock.patch.object(runtime_paths, "_pid_alive", side_effect=lambda pid: pid != 999999):
            removed = runtime_paths.sweep_tolerant_folders(parent)
        self.assertEqual({p.name for p in removed}, {dead.name, old.name})
        self.assertFalse(dead.exists())
        self.assertFalse(old.exists())
        self.assertTrue(live.exists())  # own pid is never swept
        self.assertTrue(other_live.exists())  # live pid, young
        self.assertTrue(stray.exists())  # name does not match <pid>-<rand>
        self.assertTrue((outside / "keep.txt").exists())

    def test_pid_alive_sees_this_process_and_a_finished_one(self):
        import os

        self.assertTrue(runtime_paths._pid_alive(os.getpid()))
        proc = subprocess.Popen([sys.executable, "-c", "pass"],
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        proc.wait()
        self.assertFalse(runtime_paths._pid_alive(proc.pid))

    def test_work_dir_creation_sweeps_a_dead_sibling(self):
        parent = self.dir / "lrc-tolerant-decode"
        dead = parent / "999999-aaaa"
        dead.mkdir(parents=True)
        with mock.patch.object(runtime_paths, "_TOLERANT_DIR", []), \
                mock.patch("tempfile.gettempdir", return_value=str(self.dir)), \
                mock.patch("atexit.register"), \
                mock.patch.object(runtime_paths, "_pid_alive", side_effect=lambda pid: pid != 999999):
            folder = runtime_paths._tolerant_work_dir()
        self.assertFalse(dead.exists())
        self.assertTrue(folder.is_dir())


if __name__ == "__main__":
    unittest.main()
