"""A2: per-(model, window) multimodel cache; only missing pairs reach the helper."""

from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import asr_backends  # noqa: E402
import model_cache  # noqa: E402
import multimodel_align  # noqa: E402
import runtime_base  # noqa: E402
from runtime_base import ModelCacheMiss  # noqa: E402

SPECS = ["m1", "m2", "m3"]
STEM_SHA = "ab" * 32
MODEL_IDS = {
    spec: {"model_revision": f"rev-{spec}", "model_blob_sha256": f"{index:02x}" * 32}
    for index, spec in enumerate(SPECS, start=1)
}
MESSAGES = ("helper", "non-object", "revision mismatch")
_ENV = {"LRC_MODEL_CACHE": "1", "LRC_MODEL_CACHE_ONLY": "0"}


def _windows(texts_by_window: list[list[str]]) -> list[dict[str, object]]:
    return [
        {
            "entry_index": 10 + index,
            "start": 1.0 + 5 * index,
            "end": 4.5 + 5 * index,
            "texts": list(texts),
            "target_offset": len(texts) - 1,
            "span": False,
        }
        for index, texts in enumerate(texts_by_window)
    ]


class FakeHelper:
    """Stands in for multimodel_align: deterministic per (model, window); counts work."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.loaded: list[str] = []
        self.computed: list[tuple[str, str]] = []
        self.errors: dict[str, str] = {}
        self.device = "cpu"

    @staticmethod
    def value(spec: str, window: dict[str, object]):
        if window.get("span"):
            lines = window["texts"]
        else:
            lines = window["texts"][: int(window["target_offset"]) + 1]
        base = round(float(window["start"]) + len("".join(lines)) / 100.0 + len(spec) / 1000.0 + int(spec[1:]), 6)
        if window.get("span"):
            return [round(base + 0.5 * offset, 6) for offset in range(len(lines))]
        return base

    def __call__(self, request: dict[str, object], *, timeout: float, failed: str) -> dict[str, object]:
        self.calls.append(copy.deepcopy(request))
        model_windows = request.get("model_windows")
        windows = request["windows"]
        out = {str(w["entry_index"]): {spec: None for spec in request["models"]} for w in windows}
        for spec in request["models"]:
            wanted = [w for w in windows
                      if model_windows is None or str(w["entry_index"]) in model_windows.get(spec, [])]
            if not wanted:
                continue
            self.loaded.append(spec)
            for window in wanted:
                self.computed.append((spec, str(window["entry_index"])))
                if spec in self.errors:
                    continue
                out[str(window["entry_index"])][spec] = self.value(spec, window)
        return {
            "protocol_revision": asr_backends.MULTIMODEL_PROTOCOL_REVISION,
            "device": self.device,
            "models": list(request["models"]),
            "model_identities": {spec: dict(MODEL_IDS[spec]) for spec in request["models"]},
            "windows": out,
            "errors": dict(self.errors),
        }


class WindowCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "cache"
        patches = [
            mock.patch.dict(os.environ, _ENV),
            mock.patch.object(asr_backends, "DEFAULT_MODEL_CACHE_DIR", self.root),
            mock.patch.object(runtime_base, "DEFAULT_MODEL_CACHE_DIR", self.root),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.stem = Path(self._tmp.name) / "stem.wav"
        self.stem.write_bytes(b"x")
        self.args = SimpleNamespace(model_cache=True, model_cache_only=False)

    def run_payload(self, windows, helper, *, args=None, whole_key="whole"):
        request = {"models": list(SPECS), "device": "auto", "windows": windows}
        identity = {"whole": whole_key, "windows": [w["texts"] for w in windows]}
        return asr_backends._multimodel_window_payload(
            cache_request=request,
            stem=self.stem,
            stem_sha=STEM_SHA,
            model_specs=list(SPECS),
            model_ids=MODEL_IDS,
            cache_key=model_cache.content_digest(identity),
            cache_identity=identity,
            args=args or self.args,
            timeout=5.0,
            messages=MESSAGES,
            helper_runner=helper,
        )

    def full_recompute_bytes(self, windows) -> bytes:
        with mock.patch.dict(os.environ, {"LRC_MODEL_CACHE": "0"}):
            payload, _status, stats = self.run_payload(windows, FakeHelper(), args=SimpleNamespace(model_cache=False))
        self.assertIsNone(stats)
        return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")

    def test_partial_hit_computes_only_missing_and_is_byte_identical(self) -> None:
        base = [["alpha"], ["beta", "gamma"], ["delta"]]
        first = FakeHelper()
        self.run_payload(_windows(base), first)
        self.assertEqual(len(first.computed), 9)

        changed = [["alpha"], ["beta", "CHANGED"], ["delta"]]
        windows = _windows(changed)
        second = FakeHelper()
        payload, status, stats = self.run_payload(windows, second, whole_key="whole2")
        self.assertEqual(sorted(second.computed), sorted((spec, "11") for spec in SPECS))
        self.assertEqual(status, "cache-filled")
        self.assertEqual(stats, {"pairs": 9, "cached": 6, "computed": 3, "models_loaded": 3})
        self.assertEqual(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            self.full_recompute_bytes(windows),
        )
        self.assertEqual(list(payload["windows"]), ["10", "11", "12"])
        self.assertEqual(list(payload["windows"]["10"]), SPECS)

    def test_model_with_every_window_cached_is_not_loaded(self) -> None:
        windows = _windows([["alpha"], ["beta"]])
        self.run_payload(windows, FakeHelper())
        # Drop one model's entry for one window only.
        identity = asr_backends._multimodel_window_identity(windows[0], "m2", MODEL_IDS["m2"], STEM_SHA, "auto")
        path = model_cache.cache_path(model_cache.MULTIMODEL_WINDOW_KIND, model_cache.multimodel_window_key(identity), self.root)
        path.unlink()
        helper = FakeHelper()
        payload, _status, stats = self.run_payload(windows, helper, whole_key="other")
        self.assertEqual(helper.loaded, ["m2"])
        self.assertEqual(helper.computed, [("m2", "10")])
        self.assertEqual(helper.calls[0]["models"], ["m2"])
        self.assertEqual([w["entry_index"] for w in helper.calls[0]["windows"]], [10])
        self.assertEqual(stats["models_loaded"], 1)
        self.assertEqual(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            self.full_recompute_bytes(windows),
        )

    def test_all_hit_loads_no_model_and_starts_no_subprocess(self) -> None:
        windows = _windows([["alpha"], ["beta"], ["gamma"]])
        self.run_payload(windows, FakeHelper())
        helper = FakeHelper()
        with mock.patch.object(asr_backends.subprocess, "run", side_effect=AssertionError("subprocess started")), \
                mock.patch.object(asr_backends.subprocess, "Popen", side_effect=AssertionError("subprocess started")):
            payload, status, stats = self.run_payload(windows, helper, whole_key="fresh-whole")
        self.assertEqual(helper.calls, [])
        self.assertEqual(helper.loaded, [])
        self.assertEqual(status, "window-cache-hit")
        self.assertEqual(stats["computed"], 0)
        self.assertEqual(stats["models_loaded"], 0)
        self.assertEqual(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            self.full_recompute_bytes(windows),
        )

    def test_all_hit_with_default_runner_never_calls_subprocess(self) -> None:
        windows = _windows([["alpha"], ["beta"]])
        self.run_payload(windows, FakeHelper())
        with mock.patch.object(asr_backends.subprocess, "run", side_effect=AssertionError("subprocess started")):
            payload, status, _stats = self.run_payload(windows, None, whole_key="again")
        self.assertEqual(status, "window-cache-hit")
        self.assertEqual(sorted(payload["windows"]), ["10", "11"])

    def test_whole_cache_hit_short_circuits(self) -> None:
        windows = _windows([["alpha"]])
        self.run_payload(windows, FakeHelper())
        helper = FakeHelper()
        payload, status, stats = self.run_payload(windows, helper)
        self.assertEqual(status, "cache-hit")
        self.assertIsNone(stats)
        self.assertEqual(helper.calls, [])
        self.assertIn("windows", payload)

    def test_cache_only_misses_raise_but_full_window_hits_pass(self) -> None:
        windows = _windows([["alpha"], ["beta"]])
        only = SimpleNamespace(model_cache=True, model_cache_only=True)
        with mock.patch.dict(os.environ, {"LRC_MODEL_CACHE_ONLY": "1"}):
            helper = FakeHelper()
            with self.assertRaises(ModelCacheMiss):
                self.run_payload(windows, helper, args=only)
            self.assertEqual(helper.calls, [])
        self.run_payload(windows, FakeHelper())
        with mock.patch.dict(os.environ, {"LRC_MODEL_CACHE_ONLY": "1"}):
            helper = FakeHelper()
            payload, status, _stats = self.run_payload(windows, helper, args=only, whole_key="cache-only-fresh")
            self.assertEqual(status, "window-cache-hit")
            self.assertEqual(helper.calls, [])
            # One new window: miss -> ModelCacheMiss, still no helper.
            with self.assertRaises(ModelCacheMiss):
                self.run_payload(_windows([["alpha"], ["beta"], ["new"]]), helper, args=only)
            self.assertEqual(helper.calls, [])

    def test_none_with_recorded_error_is_not_stored(self) -> None:
        windows = _windows([["alpha"]])
        helper = FakeHelper()
        helper.errors = {"m2": "boom"}
        payload, _status, _stats = self.run_payload(windows, helper)
        self.assertIsNone(payload["windows"]["10"]["m2"])
        self.assertEqual(payload["errors"], {"m2": "boom"})
        # m2 was not stored, so a later run recomputes exactly that pair.
        later = FakeHelper()
        self.run_payload(windows, later, whole_key="later")
        self.assertEqual(later.computed, [("m2", "10")])

    def test_cache_off_runs_helper_whole_and_stores_nothing(self) -> None:
        windows = _windows([["alpha"]])
        helper = FakeHelper()
        with mock.patch.dict(os.environ, {"LRC_MODEL_CACHE": "0"}):
            _payload, status, stats = self.run_payload(
                windows, helper, args=SimpleNamespace(model_cache=False)
            )
        self.assertEqual(status, "cache-filled")
        self.assertIsNone(stats)
        self.assertNotIn("model_windows", helper.calls[0])
        self.assertFalse(self.root.exists())

    def test_identity_excludes_entry_index_and_paths(self) -> None:
        a, b = _windows([["alpha"]])[0], _windows([["alpha"]])[0]
        b["entry_index"] = 99
        ida = asr_backends._multimodel_window_identity(a, "m1", MODEL_IDS["m1"], STEM_SHA, "auto")
        idb = asr_backends._multimodel_window_identity(b, "m1", MODEL_IDS["m1"], STEM_SHA, "auto")
        self.assertEqual(ida, idb)
        model_cache.assert_portable_identity(ida)
        text = json.dumps(ida)
        self.assertNotIn("stem.wav", text)
        # Any deciding field changes the key.
        keys = {model_cache.multimodel_window_key(ida)}
        for change in ({"start": 1.5}, {"end": 9.0}, {"texts": ["other"]}, {"span": True}):
            c = {**a, **change}
            keys.add(model_cache.multimodel_window_key(
                asr_backends._multimodel_window_identity(c, "m1", MODEL_IDS["m1"], STEM_SHA, "auto")))
        keys.add(model_cache.multimodel_window_key(
            asr_backends._multimodel_window_identity(a, "m2", MODEL_IDS["m2"], STEM_SHA, "auto")))
        keys.add(model_cache.multimodel_window_key(
            asr_backends._multimodel_window_identity(a, "m1", MODEL_IDS["m1"], "cd" * 32, "auto")))
        keys.add(model_cache.multimodel_window_key(
            asr_backends._multimodel_window_identity(a, "m1", MODEL_IDS["m1"], STEM_SHA, "cpu")))
        self.assertEqual(len(keys), 8)

    def test_line_after_target_does_not_change_non_span_identity(self) -> None:
        a = _windows([["alpha", "beta"]])[0]
        a["target_offset"] = 0
        b = {**a, "texts": ["alpha", "different tail"]}
        self.assertEqual(
            asr_backends._multimodel_window_identity(a, "m1", MODEL_IDS["m1"], STEM_SHA, "auto"),
            asr_backends._multimodel_window_identity(b, "m1", MODEL_IDS["m1"], STEM_SHA, "auto"),
        )

    def test_helper_model_windows_restricts_loading(self) -> None:
        loaded: list[str] = []

        def fake_load(spec, device):
            loaded.append(spec)
            return lambda window: float(window["start"])

        request = {
            "stem": str(self.stem),
            "models": ["m1", "m2"],
            "device": "cpu",
            "windows": [
                {"entry_index": 1, "start": 0.0, "end": 1.0, "texts": ["a"], "target_offset": 0},
                {"entry_index": 2, "start": 2.0, "end": 3.0, "texts": ["b"], "target_offset": 0},
            ],
            "model_windows": {"m2": [2]},
        }
        with mock.patch.object(multimodel_align, "_load", fake_load):
            reply = multimodel_align.run_request(request)
        self.assertEqual(loaded, ["m2"])
        self.assertEqual(reply["windows"]["2"]["m2"], 2.0)
        self.assertIsNone(reply["windows"]["1"]["m1"])
        self.assertIsNone(reply["windows"]["2"]["m1"])

    # ---- A2 fix1 ----

    def span_windows(self, texts_by_window):
        return [
            {"entry_index": 20 + index, "start": 2.0 + 6 * index, "end": 7.0 + 6 * index,
             "texts": list(texts), "span": True}
            for index, texts in enumerate(texts_by_window)
        ]

    def window_key(self, window, protocol_changes=None):
        with mock.patch.multiple(asr_backends, **{'SPAN_PROTOCOL_REVISION': asr_backends.SPAN_PROTOCOL_REVISION, **(protocol_changes or {})}):
            return model_cache.multimodel_window_key(
                asr_backends._multimodel_window_identity(window, "m1", MODEL_IDS["m1"], STEM_SHA, "auto"))

    def test_span_protocol_revision_is_in_identity(self) -> None:
        for window in (_windows([["alpha"]])[0], self.span_windows([["alpha", "beta"]])[0]):
            base = self.window_key(window)
            self.assertEqual(base, self.window_key(window))
            self.assertNotEqual(base, self.window_key(window, {"SPAN_PROTOCOL_REVISION": "multimodel-span-vNEXT"}))
            self.assertNotEqual(base, self.window_key(window, {"MULTIMODEL_PROTOCOL_REVISION": "multimodel-align-vNEXT"}))

    def test_span_revision_bump_misses_stored_span_windows(self) -> None:
        windows = self.span_windows([["alpha", "beta"], ["gamma"]])
        self.run_payload(windows, FakeHelper())
        hit = FakeHelper()
        self.run_payload(windows, hit, whole_key="again")
        self.assertEqual(hit.calls, [])
        bumped = FakeHelper()
        with mock.patch.object(asr_backends, "SPAN_PROTOCOL_REVISION", "multimodel-span-vNEXT"):
            self.run_payload(windows, bumped, whole_key="bumped")
        self.assertEqual(len(bumped.computed), 6)

    def test_span_windows_assemble_byte_identically_and_use_all_lines(self) -> None:
        base = self.span_windows([["alpha", "beta"], ["gamma", "delta", "eps"]])
        self.run_payload(base, FakeHelper())
        changed = self.span_windows([["alpha", "beta"], ["gamma", "delta", "CHANGED"]])
        helper = FakeHelper()
        payload, status, stats = self.run_payload(changed, helper, whole_key="span2")
        self.assertEqual(sorted(helper.computed), sorted((spec, "21") for spec in SPECS))
        self.assertEqual(stats, {"pairs": 6, "cached": 3, "computed": 3, "models_loaded": 3})
        self.assertIsInstance(payload["windows"]["20"]["m1"], list)
        self.assertEqual(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            self.full_recompute_bytes(changed),
        )

    def test_helper_device_differing_from_cached_recomputes_everything(self) -> None:
        windows = _windows([["alpha"], ["beta"]])
        self.run_payload(windows, FakeHelper())  # stored on cpu
        changed = _windows([["alpha"], ["CHANGED"]])
        helper = FakeHelper()
        helper.device = "cuda"
        payload, status, stats = self.run_payload(changed, helper, whole_key="dev")
        self.assertEqual(len(helper.calls), 2)
        self.assertEqual(len(helper.calls[0]["windows"]), 1)  # first try: only the missing window
        self.assertEqual(len(helper.calls[1]["windows"]), 2)  # retry: everything, nothing mixed
        self.assertEqual(payload["device"], "cuda")
        self.assertEqual(stats["cached"], 0)
        self.assertEqual(stats["computed"], 6)
        for row in payload["windows"].values():
            for spec in SPECS:
                self.assertIsNotNone(row[spec])
        with mock.patch.dict(os.environ, {"LRC_MODEL_CACHE": "0"}):
            helper_full = FakeHelper()
            helper_full.device = "cuda"
            full, _s, _t = self.run_payload(changed, helper_full, args=SimpleNamespace(model_cache=False))
        self.assertEqual(json.dumps(payload, sort_keys=True), json.dumps(full, sort_keys=True))

    def test_cached_windows_from_two_devices_are_all_recomputed_on_auto(self) -> None:
        first = _windows([["alpha"]])
        second = _windows([["beta"]])
        second[0]["entry_index"] = 11
        self.run_payload(first, FakeHelper())
        cuda = FakeHelper()
        cuda.device = "cuda"
        self.run_payload(second, cuda, whole_key="cuda-run")
        both = first + second
        helper = FakeHelper()
        payload, _status, stats = self.run_payload(both, helper, whole_key="both")
        self.assertEqual(stats["cached"], 0)
        self.assertEqual(stats["computed"], 6)
        self.assertEqual(len(helper.calls), 1)
        self.assertEqual(payload["device"], "cpu")

    def test_all_hit_on_auto_reports_the_stored_device(self) -> None:
        windows = _windows([["alpha"]])
        stored = FakeHelper()
        stored.device = "cuda"
        self.run_payload(windows, stored)
        helper = FakeHelper()
        payload, status, _stats = self.run_payload(windows, helper, whole_key="all-hit")
        self.assertEqual(status, "window-cache-hit")
        self.assertEqual(helper.calls, [])
        self.assertEqual(payload["device"], "cuda")

    def test_mms_subprocess_failure_raises_and_run_request_records_error(self) -> None:
        window = {"entry_index": 5, "start": 0.0, "end": 2.0, "texts": ["a"], "target_offset": 0,
                  "stem": str(self.stem)}
        failed = SimpleNamespace(returncode=3, stdout="", stderr="CUDA out of memory")
        with mock.patch.object(multimodel_align.subprocess, "run", return_value=failed):
            with self.assertRaises(RuntimeError) as caught:
                multimodel_align._mms(window, "cpu")
            self.assertIn("out of memory", str(caught.exception))
            with mock.patch.object(multimodel_align, "_load", lambda spec, device: (lambda row: multimodel_align._mms(row, device))):
                reply = multimodel_align.run_request({
                    "stem": str(self.stem), "models": ["mms"], "device": "cpu", "windows": [window],
                })
        self.assertIsNone(reply["windows"]["5"]["mms"])
        self.assertIn("mms", reply["errors"])
        self.assertIn("RuntimeError", reply["errors"]["mms"])

    def test_mms_failure_is_not_cached_and_output_matches_full_recompute(self) -> None:
        windows = _windows([["alpha"], ["beta"]])
        failing = {"on": True}

        def helper(request, *, timeout, failed):
            def load(spec, device):
                def run(row):
                    if failing["on"] and spec == "m2":
                        return multimodel_align._mms(row, device)
                    return FakeHelper.value(spec, row)
                return run
            failed_run = SimpleNamespace(returncode=1, stdout="", stderr="boom")
            with mock.patch.object(multimodel_align, "_load", load), \
                    mock.patch.object(multimodel_align.subprocess, "run", return_value=failed_run):
                reply = multimodel_align.run_request({**request, "device": "cpu"})
            reply["model_identities"] = {spec: dict(MODEL_IDS[spec]) for spec in request["models"]}
            return reply

        payload, _status, _stats = self.run_payload(windows, helper)
        # Same output a full recompute gives: None for the failed model, the error recorded.
        self.assertTrue(all(row["m2"] is None for row in payload["windows"].values()))
        self.assertIn("m2", payload["errors"])
        with mock.patch.dict(os.environ, {"LRC_MODEL_CACHE": "0"}):
            full, _s, _t = self.run_payload(windows, helper, args=SimpleNamespace(model_cache=False))
        self.assertEqual(json.dumps(payload["windows"], sort_keys=True), json.dumps(full["windows"], sort_keys=True))
        # Nothing stored for m2: once the subprocess works again, exactly those pairs are computed.
        failing["on"] = False
        later = FakeHelper()
        later_payload, _s, stats = self.run_payload(windows, later, whole_key="later")
        self.assertEqual(sorted(later.computed), [("m2", "10"), ("m2", "11")])
        self.assertTrue(all(row["m2"] is not None for row in later_payload["windows"].values()))
        self.assertEqual(later_payload["errors"], {})


if __name__ == "__main__":
    unittest.main()
