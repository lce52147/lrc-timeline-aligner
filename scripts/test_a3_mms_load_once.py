"""A3: the multimodel ``mms`` model loads MMS_FA once per request, same bytes as per-window ctc_align.py."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import unittest
import wave
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import torch
import torchaudio

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import ctc_align  # noqa: E402
import multimodel_align  # noqa: E402

REAL_MMS_FA = torchaudio.pipelines.MMS_FA
REAL_RUN = subprocess.run


class _ConvBlock(torch.nn.Module):
    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.kernel_size = 400
        self.stride = 320
        self.conv = torch.nn.Conv1d(1, 8, 400, stride=320)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=generator) * 0.05)
            self.conv.bias.copy_(torch.randn(self.conv.bias.shape, generator=generator) * 0.05)


class _Extractor(torch.nn.Module):
    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.conv_layers = torch.nn.ModuleList([_ConvBlock(generator)])

    def forward(self, waveform, length):
        return self.conv_layers[0].conv(waveform.unsqueeze(1)).transpose(1, 2), None


class _Inner(torch.nn.Module):
    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.feature_extractor = _Extractor(generator)


class FakeMmsModel(torch.nn.Module):
    """Deterministic stand-in with the MMS_FA surface ctc_align uses (fixed weights, no RNG at call time)."""

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(1234)
        self.model = _Inner(generator)
        self.head = torch.nn.Linear(8, len(REAL_MMS_FA.get_dict()))
        with torch.no_grad():
            self.head.weight.copy_(torch.randn(self.head.weight.shape, generator=generator))
            self.head.bias.copy_(torch.randn(self.head.bias.shape, generator=generator))

    def forward(self, waveform):
        features, _ = self.model.feature_extractor(waveform, None)
        return torch.log_softmax(self.head(features), dim=-1), None


class FakeBundle:
    """Fake MMS_FA: fake model, real (offline) tokenizer and aligner."""

    def __init__(self) -> None:
        self.loads = 0
        self.models: list[weakref.ref] = []
        self.flags_at_load: list[bool] = []

    def get_model(self, with_star: bool = True) -> FakeMmsModel:
        assert with_star is False
        self.loads += 1
        self.flags_at_load.append(torch.backends.cudnn.benchmark)
        model = FakeMmsModel()
        self.models.append(weakref.ref(model))
        return model

    def get_tokenizer(self):
        return REAL_MMS_FA.get_tokenizer()

    def get_aligner(self):
        return REAL_MMS_FA.get_aligner()


class FailingBundle(FakeBundle):
    """Fake MMS_FA whose model raises ``error`` on forward call ``fail_on`` (a CUDA failure stand-in)."""

    def __init__(self, fail_on: int, error: Exception) -> None:
        super().__init__()
        self.fail_on = fail_on
        self.error = error
        self.forwards = 0

    def get_model(self, with_star: bool = True) -> FakeMmsModel:
        model = super().get_model(with_star)
        forward = model.forward

        def failing(waveform):
            self.forwards += 1
            if self.forwards == self.fail_on:
                # A fresh instance: a stored one would keep its traceback (and the model) alive.
                raise type(self.error)(*self.error.args)
            return forward(waveform)

        model.forward = failing
        return model


# Runs the real ctc_align.py __main__ with the fake bundle in a child process.
SHIM = f"""
import runpy, sys
sys.path.insert(0, {str(SCRIPTS)!r})
import torchaudio
import test_a3_mms_load_once as T
torchaudio.pipelines.MMS_FA = T.FakeBundle()
script = {str(SCRIPTS / "ctc_align.py")!r}
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
"""


def _write_wav(path: Path, seconds: float = 8.0) -> None:
    rng = np.random.default_rng(7)
    t = np.arange(int(16_000 * seconds)) / 16_000
    signal = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 0.7 * t)) + 0.05 * rng.standard_normal(t.size)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


def _no_ctc_align_subprocess(command, **kwargs):
    # ffmpeg decoding still runs; a ctc_align.py child must not.
    if any(str(part).endswith("ctc_align.py") for part in command):
        raise AssertionError("ctc_align.py subprocess started")
    return REAL_RUN(command, **kwargs)


class MmsLoadOnceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory(prefix="a3-mms-")
        self.root = Path(self.temp.name)
        self.stem = self.root / "song.wav"
        _write_wav(self.stem)
        self.shim = self.root / "ctc_align_shim.py"
        self.shim.write_text(SHIM, encoding="utf-8")
        self.windows = [
            {"entry_index": 1, "start": 0.0, "end": 3.2, "texts": ["さくら", "あめ"], "target_offset": 1},
            {"entry_index": 2, "start": 2.4567, "end": 6.0004, "texts": ["そら"], "target_offset": 0},
            {"entry_index": 3, "start": 1.0, "end": 7.5, "texts": ["ほし", "つき", "うみ"], "span": True},
        ]
        self.cli_outputs: list[bytes] = []
        self.addCleanup(self.temp.cleanup)

    def _cli_run(self, command, **kwargs):
        # The per-window subprocess _mms starts, pointed at the shim so it sees the fake model.
        if not str(command[1]).endswith("ctc_align.py"):
            return REAL_RUN(command, **kwargs)
        proc = REAL_RUN([command[0], str(self.shim), *command[2:]], **kwargs)
        output = Path(command[command.index("--output") + 1])
        self.cli_outputs.append(output.read_bytes() if output.is_file() else b"")
        return proc

    def _request(self, windows=None) -> dict:
        return {
            "stem": str(self.stem), "models": ["mms"], "device": "cpu",
            "windows": windows if windows is not None else self.windows,
        }

    def _run_in_process(self, bundle: FakeBundle, windows=None) -> dict:
        with mock.patch.object(torchaudio.pipelines, "MMS_FA", bundle), \
                mock.patch.dict(os.environ, {multimodel_align.MMS_SUBPROCESS_ENV: "0"}), \
                mock.patch.object(multimodel_align.subprocess, "run", side_effect=_no_ctc_align_subprocess):
            return multimodel_align.run_request(self._request(windows))

    def _run_subprocess(self, windows=None) -> dict:
        with mock.patch.dict(os.environ, {multimodel_align.MMS_SUBPROCESS_ENV: "1"}), \
                mock.patch.object(multimodel_align.subprocess, "run", side_effect=self._cli_run):
            return multimodel_align.run_request(self._request(windows))

    def test_one_request_loads_mms_fa_once_and_keeps_nothing(self) -> None:
        bundle = FakeBundle()
        reply = self._run_in_process(bundle)
        self.assertEqual(bundle.loads, 1)
        self.assertEqual(reply["errors"], {})
        self.assertTrue(all(reply["windows"][str(w["entry_index"])]["mms"] is not None for w in self.windows))
        gc.collect()
        self.assertIsNone(bundle.models[0](), "model must not outlive its request")
        # No cross-song residency: the next request loads again.
        self._run_in_process(bundle)
        self.assertEqual(bundle.loads, 2)

    def test_in_process_output_json_is_byte_identical_to_subprocess(self) -> None:
        sub_reply = self._run_subprocess()
        self.assertEqual(len(self.cli_outputs), len(self.windows))
        self.assertEqual(sub_reply["errors"], {})
        bundle = FakeBundle()
        mms = multimodel_align.MmsFA("cpu")
        with mock.patch.object(torchaudio.pipelines, "MMS_FA", bundle):
            for index, window in enumerate(self.windows):
                payload = mms.payload({**window, "stem": str(self.stem.resolve())})
                written = self.root / f"in_process_{index}.json"
                written.write_text(ctc_align.payload_json(payload), encoding="utf-8")
                self.assertEqual(written.read_bytes(), self.cli_outputs[index], window)
        self.assertEqual(bundle.loads, 1)
        in_reply = self._run_in_process(FakeBundle())
        self.assertEqual(json.dumps(in_reply, sort_keys=True), json.dumps(sub_reply, sort_keys=True))

    def test_errors_match_subprocess_and_other_windows_still_run(self) -> None:
        windows = [
            {"entry_index": 1, "start": 0.0, "end": 3.0, "texts": ["!!!"], "target_offset": 0},
            {"entry_index": 2, "start": 2.0, "end": 6.0, "texts": ["そら"], "target_offset": 0},
        ]
        sub_reply = self._run_subprocess(windows)
        bundle = FakeBundle()
        in_reply = self._run_in_process(bundle, windows)
        self.assertEqual(json.dumps(in_reply["windows"], sort_keys=True), json.dumps(sub_reply["windows"], sort_keys=True))
        self.assertIsNone(in_reply["windows"]["1"]["mms"])
        self.assertIsNotNone(in_reply["windows"]["2"]["mms"])
        expected = "run:RuntimeError:ctc_align exit 1: ERROR: Could not romanize transcript entries: [1]"
        self.assertEqual(in_reply["errors"]["mms"], expected)
        # The child's stderr tail may carry import warnings before its ERROR line.
        self.assertTrue(sub_reply["errors"]["mms"].startswith("run:RuntimeError:ctc_align exit 1: "))
        self.assertTrue(sub_reply["errors"]["mms"].endswith("ERROR: Could not romanize transcript entries: [1]"))
        self.assertEqual(bundle.loads, 1)

    def test_failed_load_is_retried_on_the_next_window(self) -> None:
        bundle = FakeBundle()
        real_get_model = bundle.get_model
        calls = {"n": 0}

        def flaky(with_star: bool = True):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("load failed")
            return real_get_model(with_star)

        bundle.get_model = flaky
        reply = self._run_in_process(bundle, self.windows[:2])
        self.assertIsNone(reply["windows"]["1"]["mms"])
        self.assertIsNotNone(reply["windows"]["2"]["mms"])
        self.assertEqual(reply["errors"]["mms"], "run:RuntimeError:ctc_align exit 1: ERROR: load failed")
        self.assertEqual(bundle.loads, 1)

    def test_runs_with_fresh_process_torch_flags_and_restores_them(self) -> None:
        bundle = FakeBundle()
        previous = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = not multimodel_align._FRESH_TORCH_FLAGS["cudnn_benchmark"]
        try:
            self._run_in_process(bundle, self.windows[:1])
            self.assertEqual(bundle.flags_at_load, [multimodel_align._FRESH_TORCH_FLAGS["cudnn_benchmark"]])
            self.assertEqual(torch.backends.cudnn.benchmark, not multimodel_align._FRESH_TORCH_FLAGS["cudnn_benchmark"])
        finally:
            torch.backends.cudnn.benchmark = previous

    def _run_in_process_with_fallback(self, bundle: FakeBundle, windows=None) -> tuple[dict, list[bool]]:
        # In-process mms whose CUDA fallback may start ctc_align.py (pointed at the shim).
        released: list[bool] = []

        def run(command, **kwargs):
            if str(command[1]).endswith("ctc_align.py"):
                gc.collect()
                released.append(all(ref() is None for ref in bundle.models))
            return self._cli_run(command, **kwargs)

        with mock.patch.object(torchaudio.pipelines, "MMS_FA", bundle), \
                mock.patch.dict(os.environ, {multimodel_align.MMS_SUBPROCESS_ENV: "0"}), \
                mock.patch.object(multimodel_align.subprocess, "run", side_effect=run):
            return multimodel_align.run_request(self._request(windows)), released

    def _assert_cuda_failure_falls_back(self, error: Exception) -> None:
        sub_reply = self._run_subprocess()
        sub_outputs = list(self.cli_outputs)
        self.assertEqual(sub_reply["errors"], {})
        self.cli_outputs.clear()
        bundle = FailingBundle(fail_on=2, error=error)
        in_reply, released = self._run_in_process_with_fallback(bundle)
        # Window 1 ran in process; window 2 failed there and was rerun by the
        # subprocess, and window 3 went straight to the subprocess.
        self.assertEqual(bundle.forwards, 2)
        self.assertEqual(bundle.loads, 1)
        self.assertEqual(self.cli_outputs, sub_outputs[1:])
        self.assertEqual(released, [True, True], "in-process model must be dropped before the subprocess runs")
        self.assertEqual(in_reply["errors"], {})
        self.assertEqual(json.dumps(in_reply, sort_keys=True), json.dumps(sub_reply, sort_keys=True))

    def test_oom_reruns_the_window_and_the_rest_in_the_subprocess(self) -> None:
        self._assert_cuda_failure_falls_back(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))

    def test_cuda_runtime_error_reruns_the_window_and_the_rest_in_the_subprocess(self) -> None:
        self._assert_cuda_failure_falls_back(RuntimeError("CUDA error: an illegal memory access was encountered"))

    def test_cudnn_error_is_a_cuda_failure_and_romanize_error_is_not(self) -> None:
        self.assertTrue(multimodel_align._is_cuda_failure(RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR")))
        self.assertTrue(multimodel_align._is_cuda_failure(torch.OutOfMemoryError("out of memory")))
        self.assertFalse(multimodel_align._is_cuda_failure(RuntimeError("Could not romanize transcript entries: [1]")))
        self.assertFalse(multimodel_align._is_cuda_failure(ValueError("CUDA")))

    def test_empty_cache_after_every_in_process_window(self) -> None:
        mms = multimodel_align.MmsFA("cuda")
        counts: list[int] = []
        empty_cache = mock.Mock()

        def align(*args, **kwargs):
            counts.append(empty_cache.call_count)
            return {"entries": [{"start": 1.25}]}

        with mock.patch.object(multimodel_align.C, "align_transcript", side_effect=align), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "empty_cache", empty_cache):
            for window in self.windows[:2]:
                self.assertEqual(mms({**window, "stem": str(self.stem)}), 1.25)
        self.assertEqual(counts, [0, 1])
        self.assertEqual(empty_cache.call_count, 2)

    def test_env_flag_selects_the_per_window_subprocess(self) -> None:
        with mock.patch.dict(os.environ, {multimodel_align.MMS_SUBPROCESS_ENV: "1"}):
            self.assertNotIsInstance(multimodel_align._load("mms", "cpu"), multimodel_align.MmsFA)
        with mock.patch.dict(os.environ, {multimodel_align.MMS_SUBPROCESS_ENV: ""}):
            self.assertIsInstance(multimodel_align._load("mms", "cpu"), multimodel_align.MmsFA)


if __name__ == "__main__":
    unittest.main()
