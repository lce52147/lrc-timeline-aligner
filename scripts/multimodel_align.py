"""One-process bounded-window multi-model CTC alignment helper.

The JSON protocol is intentionally path-and-request based so the caller can
persist its complete response under the normal model-output cache. Models are
loaded one at a time; failures for one model remain explicit in
the response and never become an invented timestamp.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Callable

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctc_align as C  # noqa: E402
from multimodel_consensus import (  # noqa: E402
    MODEL_SPECS,
    PROTOCOL_REVISION,
    hf_model_load_options,
    model_identity,
)
SAMPLE_RATE = 16_000
DEFAULT_MODELS = MODEL_SPECS


def _native(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", str(text))
        if ch.isalnum()
    ).lower()


def _roman(text: str) -> str:
    converter = C.build_romanizer()
    tagger = C.build_unidic_tagger()
    return C.transcript_romanize(converter, tagger, str(text))[0]


def _line_starts(
    log_probs: torch.Tensor,
    line_tokens: list[list[int]],
    blank: int,
    seconds_per_frame: float,
    start: float,
) -> list[float | None]:
    """Forced-align every line at once; first-token start per line (None if absent)."""
    flattened = [token for part in line_tokens for token in part]
    if not flattened or log_probs.shape[0] < len(flattened):
        return [None] * len(line_tokens)
    target_tensor = torch.tensor(
        [flattened], dtype=torch.int32, device=log_probs.device
    )
    alignment, scores = torchaudio.functional.forced_align(
        log_probs[None], target_tensor, blank=blank
    )
    spans = torchaudio.functional.merge_tokens(
        alignment[0], scores[0].exp()
    )
    result: list[float | None] = []
    first = 0
    for part in line_tokens:
        if part and first < len(spans):
            result.append(round(start + spans[first].start * seconds_per_frame, 3))
        else:
            result.append(None)
        first += len(part)
    return result


def _first_token(
    log_probs: torch.Tensor,
    line_tokens: list[list[int]],
    blank: int,
    seconds_per_frame: float,
    start: float,
    row: dict[str, Any] | None = None,
) -> float | list[float | None] | None:
    """Start of the target (last) line, or every line's start for a span window."""
    starts = _line_starts(log_probs, line_tokens, blank, seconds_per_frame, start)
    if row is not None and row.get("span"):
        return starts
    return starts[-1] if starts else None


def _window(row: dict[str, Any]) -> tuple[float, float]:
    start = max(0.0, float(row["start"]))
    end = float(row["end"])
    if end <= start:
        raise ValueError("window end must be after start")
    return start, end


def _lines(row: dict[str, Any]) -> list[str]:
    texts = row.get("texts")
    if not isinstance(texts, list) or not all(isinstance(x, str) for x in texts):
        raise ValueError("window texts must be a list of strings")
    if row.get("span"):
        # Span windows align the whole text between two trusted anchors and
        # report every line, instead of stopping at one target line.
        return list(texts)
    target = int(row["target_offset"])
    if not (0 <= target < len(texts)):
        raise ValueError("window target_offset is outside texts")
    return texts[:target + 1]


def _frame_seconds(
    samples: int, frames: int, row: dict[str, Any] | None = None, start: float = 0.0, end: float = 0.0
) -> float:
    """Seconds per CTC frame.

    Span windows use the audio actually decoded: a window that reaches past
    the end of the file is decoded short, and dividing the requested window
    by the frame count would stretch every frame. Strict (non-span) windows
    keep the requested-window stride, so their output and cache entries stay
    exactly as before.
    """
    if row is not None and not row.get("span"):
        return (end - start) / max(1, int(frames))
    return (float(samples) / SAMPLE_RATE) / max(1, int(frames))


class HFCtc:
    def __init__(self, name: str, text_mode: str, device: str) -> None:
        from transformers import (
            AutoFeatureExtractor,
            AutoModelForCTC,
            AutoTokenizer,
            Wav2Vec2Processor,
        )

        model_options = hf_model_load_options(name)
        common_options = {
            "revision": model_options["revision"],
            "local_files_only": True,
        }
        self.processor = Wav2Vec2Processor(
            feature_extractor=AutoFeatureExtractor.from_pretrained(name, **common_options),
            tokenizer=AutoTokenizer.from_pretrained(name, **common_options),
        )
        self.model = (
            AutoModelForCTC.from_pretrained(name, **model_options)
            .to(device)
            .eval()
        )
        self.device = device
        self.text_mode = text_mode
        self.vocab = self.processor.tokenizer.get_vocab()
        self.blank = int(self.processor.tokenizer.pad_token_id or 0)
        self.lower = any(
            key.isalpha() and key.islower() for key in self.vocab
        )

    def _tokens(self, text: str) -> list[int]:
        normalized = _roman(text) if self.text_mode == "roman" else _native(text)
        if not self.lower:
            normalized = normalized.upper()
        return [
            int(self.vocab[char])
            for char in normalized
            if char in self.vocab
        ]

    def __call__(self, row: dict[str, Any]) -> float | None:
        start, end = _window(row)
        audio = C.decode_audio(Path(str(row["stem"])), start, end)
        values = audio.squeeze(0).numpy()
        inputs = self.processor(
            values, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = self.model(
                inputs.input_values.to(self.device)
            ).logits[0]
        lines = [_lines(row)[0]] if len(_lines(row)) == 1 else _lines(row)
        tokens = [self._tokens(text) for text in lines]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        return _first_token(
            log_probs,
            tokens,
            self.blank,
            _frame_seconds(values.shape[-1], log_probs.shape[0], row, start, end),
            start,
            row,
        )


class Mms1b(HFCtc):
    def __init__(self, lang: str, text_mode: str, device: str) -> None:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        name = "facebook/mms-1b-all"
        model_options = hf_model_load_options(name)
        common_options = {
            "revision": model_options["revision"],
            "local_files_only": True,
        }
        self.processor = AutoProcessor.from_pretrained(
            name, target_lang=lang, **common_options
        )
        self.model = (
            Wav2Vec2ForCTC.from_pretrained(
                name, target_lang=lang, ignore_mismatched_sizes=True, **model_options
            )
            .to(device)
            .eval()
        )
        self.device = device
        self.text_mode = text_mode
        self.vocab = self.processor.tokenizer.get_vocab()
        self.blank = int(self.processor.tokenizer.pad_token_id or 0)
        self.lower = any(
            key.isalpha() and key.islower() for key in self.vocab
        )


class TorchaudioEnglish:
    def __init__(self, device: str) -> None:
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_LARGE_960H
        self.model = bundle.get_model().to(device).eval()
        self.labels = bundle.get_labels()
        self.index = {char: index for index, char in enumerate(self.labels)}
        self.device = device

    def __call__(self, row: dict[str, Any]) -> float | None:
        start, end = _window(row)
        audio = C.decode_audio(Path(str(row["stem"])), start, end).to(self.device)
        with torch.inference_mode():
            emissions, _ = self.model(audio)
        log_probs = torch.log_softmax(emissions[0].float(), dim=-1)
        tokens = [
            [
                self.index[char]
                for char in _roman(text).upper()
                if char in self.index
            ]
            for text in _lines(row)
        ]
        return _first_token(
            log_probs,
            tokens,
            0,
            _frame_seconds(audio.shape[-1], log_probs.shape[0], row, start, end),
            start,
            row,
        )


def _mms(row: dict[str, Any], device: str) -> float | None:
    start, end = _window(row)
    with tempfile.TemporaryDirectory(prefix="lrc-multimodel-") as temp:
        transcript = Path(temp) / "transcript.json"
        output = Path(temp) / "output.json"
        transcript.write_text(
            json.dumps(_lines(row), ensure_ascii=False),
            encoding="utf-8",
        )
        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "ctc_align.py"),
            "--audio", str(row["stem"]),
            "--transcript", str(transcript),
            "--output", str(output),
            "--device", device,
            "--start", f"{start:.3f}",
            "--end", f"{end:.3f}",
        ]
        proc = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode or not output.is_file():
            # A failed subprocess is not an answer: raise so run_request records the error.
            raise RuntimeError(f"ctc_align exit {proc.returncode}: {(proc.stderr or '')[-300:].strip()}")
        return _mms_value(json.loads(output.read_text(encoding="utf-8")), row)


def _mms_value(payload: dict[str, Any], row: dict[str, Any]) -> float | list[float | None] | None:
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        return None
    if row.get("span"):
        return [
            round(float(item["start"]), 3)
            if isinstance(item, dict) and isinstance(item.get("start"), (int, float))
            else None
            for item in entries
        ]
    value = entries[-1].get("start")
    return round(float(value), 3) if isinstance(value, (int, float)) else None


def _torch_flags() -> dict[str, Any]:
    return {
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "default_dtype": torch.get_default_dtype(),
    }


def _set_torch_flags(flags: dict[str, Any]) -> None:
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_float32_matmul_precision(flags["matmul_precision"])
    torch.use_deterministic_algorithms(flags["deterministic"], warn_only=flags["deterministic_warn_only"])
    torch.set_default_dtype(flags["default_dtype"])


# What a fresh ctc_align.py process starts with (nothing has run yet here).
_FRESH_TORCH_FLAGS = _torch_flags()
MMS_SUBPROCESS_ENV = "LRC_MULTIMODEL_MMS_SUBPROCESS"

_CUDA_ERROR_TYPES = tuple(
    kind
    for kind in (getattr(torch, "OutOfMemoryError", None), getattr(torch, "AcceleratorError", None))
    if isinstance(kind, type)
)
_CUDA_ERROR_TEXT = re.compile(r"CUDA|cuDNN|CUBLAS|cuFFT|CUSOLVER|CUSPARSE|out of memory")


def _is_cuda_failure(exc: BaseException) -> bool:
    # OOM, CUDA/cuDNN/cuBLAS errors: things a fresh process (new CUDA context
    # and allocator) may not hit.  Anything else is the window's own error.
    if _CUDA_ERROR_TYPES and isinstance(exc, _CUDA_ERROR_TYPES):
        return True
    return isinstance(exc, RuntimeError) and bool(_CUDA_ERROR_TEXT.search(str(exc)))


def _empty_cuda_cache(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _try_empty_cuda_cache(device: str) -> None:
    # Best effort: after a sticky CUDA error empty_cache raises too.
    try:
        _empty_cuda_cache(device)
    except Exception:
        pass


class MmsFA:
    """MMS_FA loaded once per request; each window runs ctc_align's own code.

    The model lives on this instance only: run_request drops it after the
    last window, so nothing stays resident across songs.  Inputs go through
    the same text round trip the per-window ``_mms`` subprocess used (.3f
    window bounds, JSON transcript), so the output is the same bytes.

    The CUDA cache is emptied after every window.  A CUDA failure (OOM,
    CUDA/cuDNN error) drops the model and reruns that window, and every later
    one, through the ``_mms`` subprocess, which gets a fresh CUDA context as
    each window did before.
    """

    def __init__(self, device: str) -> None:
        self.device = device
        self.loaded: tuple[Any, Any, Any] | None = None
        self.romanizers: tuple[Any, Any] | None = None
        self.loads = 0
        self.in_process = True

    def _model(self, device: str) -> tuple[Any, Any, Any]:
        # Loaded at the point the CLI loads it; a failed load is retried on the
        # next window, as a new subprocess would.
        if self.loaded is None:
            self.loaded = C.load_mms_fa(device)
            self.loads += 1
        return self.loaded

    def payload(self, row: dict[str, Any]) -> dict[str, Any]:
        start, end = _window(row)
        start, end = float(f"{start:.3f}"), float(f"{end:.3f}")
        transcript = json.dumps(_lines(row), ensure_ascii=False)
        transcript.encode("utf-8")  # the subprocess path failed here writing transcript.json
        lines = json.loads(transcript)
        previous = _torch_flags()
        _set_torch_flags(_FRESH_TORCH_FLAGS)
        try:
            C.check_window(start, end)
            lines = C.check_transcript(lines)
            if self.romanizers is None:
                self.romanizers = C.build_romanizers("auto")
            converter, tagger = self.romanizers
            return C.align_transcript(
                Path(str(row["stem"])), lines, converter, tagger, self.device, start, end, self._model
            )
        except Exception as exc:
            if _is_cuda_failure(exc):
                raise  # __call__ reruns the window in a subprocess
            # Same error the subprocess path raises for its "ERROR: ..." exit 1.
            raise RuntimeError(f"ctc_align exit 1: {f'ERROR: {exc}'[-300:].strip()}") from exc
        finally:
            _set_torch_flags(previous)

    def __call__(self, row: dict[str, Any]) -> float | list[float | None] | None:
        if self.in_process:
            try:
                try:
                    payload = self.payload(row)
                finally:
                    # Must not replace the window's own error; a sticky CUDA
                    # error shows up again on the next window's forward.
                    _try_empty_cuda_cache(self.device)
            except Exception as exc:
                if not _is_cuda_failure(exc):
                    raise
                print(
                    f"mms: {type(exc).__name__} in process; this window and the rest run in ctc_align subprocesses",
                    file=sys.stderr, flush=True,
                )
            else:
                return _mms_value(payload, row)
            # Outside the except block, so the traceback's tensors are gone too.
            self.in_process = False
            self.loaded = None
            gc.collect()
            _try_empty_cuda_cache(self.device)
        return _mms(row, self.device)


def _load(spec: str, device: str) -> Callable[[dict[str, Any]], float | None]:
    if spec == "mms":
        if os.environ.get(MMS_SUBPROCESS_ENV) == "1":
            return lambda row: _mms(row, device)
        return MmsFA(device)
    if spec.startswith("mms1b:"):
        _, lang, text_mode = spec.split(":", 2)
        return Mms1b(lang, text_mode, device)
    if spec.startswith("en-ctc:torchaudio:"):
        return TorchaudioEnglish(device)
    if spec.startswith("en-ctc:"):
        _, name, text_mode = spec.split(":", 2)
        return HFCtc(name, text_mode, device)
    if spec.startswith("ja-ctc:"):
        _, name, text_mode = spec.split(":", 2)
        return HFCtc(name, text_mode, device)
    raise ValueError(f"unsupported multimodel spec: {spec}")


def _model_identity(spec: str) -> dict[str, str]:
    return model_identity(spec)

def run_request(request: dict[str, Any]) -> dict[str, Any]:
    if request.get("protocol_revision", PROTOCOL_REVISION) != PROTOCOL_REVISION:
        raise ValueError("unsupported multimodel protocol revision")
    stem = Path(str(request["stem"])).expanduser().resolve()
    if not stem.is_file():
        raise FileNotFoundError(stem)
    device = str(request.get("device") or "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    raw_models = request.get("models") or list(DEFAULT_MODELS)
    models = [str(item) for item in raw_models]
    raw_windows = request.get("windows")
    if not isinstance(raw_windows, list):
        raise ValueError("windows must be a list")
    windows = []
    for raw in raw_windows:
        if not isinstance(raw, dict):
            raise ValueError("window must be an object")
        windows.append({**raw, "stem": str(stem)})
    # Optional per-model restriction ({spec: [entry_index, ...]}): a model with
    # nothing to run is never loaded. Absent = every model runs every window.
    raw_model_windows = request.get("model_windows")
    model_windows: dict[str, set[str]] | None = None
    if raw_model_windows is not None:
        if not isinstance(raw_model_windows, dict):
            raise ValueError("model_windows must be an object")
        model_windows = {
            str(spec): {str(int(index)) for index in indexes}
            for spec, indexes in raw_model_windows.items()
        }
    errors: dict[str, str] = {}
    outputs: dict[str, dict[str, float | None]] = {
        str(int(window["entry_index"])): {spec: None for spec in models}
        for window in windows
    }
    for spec in models:
        wanted = windows
        if model_windows is not None:
            allowed = model_windows.get(spec, set())
            wanted = [w for w in windows if str(int(w["entry_index"])) in allowed]
            if not wanted:
                continue
        model: Callable[[dict[str, Any]], float | None] | None = None
        try:
            model = _load(spec, device)
            for window in wanted:
                entry_index = str(int(window["entry_index"]))
                try:
                    outputs[entry_index][spec] = model(window)
                except Exception as exc:
                    errors.setdefault(spec, f"run:{type(exc).__name__}:{exc}")
        except Exception as exc:
            errors[spec] = f"load:{type(exc).__name__}:{exc}"
        finally:
            del model
            gc.collect()
            # A sticky CUDA error must not take the other models' results down.
            _try_empty_cuda_cache(device)
    return {
        "protocol_revision": PROTOCOL_REVISION,
        "device": device,
        "models": models,
        "model_identities": {spec: _model_identity(spec) for spec in models},
        "windows": outputs,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()
    source = (
        args.request.read_text(encoding="utf-8")
        if args.request is not None
        else sys.stdin.read()
    )
    request = json.loads(source)
    response = run_request(request)
    sys.stdout.write(json.dumps(response, ensure_ascii=False, sort_keys=True))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


