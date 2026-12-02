import random
import subprocess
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


if __name__ == "__main__":
    unittest.main()
