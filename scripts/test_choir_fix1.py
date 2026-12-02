"""CHOIR-FIX1: the order stage is monotone by construction; runtime wiring and switches."""
import argparse
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import asr_backends
import auto_lrc
import multimodel_consensus as mc
from multimodel_consensus import (
    enforce_lyric_order,
    questioned_overrides,
    suspect_rows,
    vocal_active_end,
    vocal_onsets,
    vocal_silences,
)
from report_trust import FINAL_LINE_TRUST_CLASSIFICATION, self_check_flags_require_review
from runtime_base import canonicalize_lrc_time


def merged(times, replacements):
    result = list(times)
    for index, item in replacements.items():
        result[index] = item.seconds
    return result


def non_decreasing(values):
    return all(b >= a for a, b in zip(values, values[1:]))


class OrderMonotoneByConstruction(unittest.TestCase):
    def test_reviewer_probe_pinned_row_inside_run(self):  # claude-19 P1
        times = [10, 20, 12, 13, 30]
        out = enforce_lyric_order(times, [True, True, True, False, True])
        self.assertTrue(non_decreasing(merged(times, out)))

    def test_gemini_probe_pinned_rows_in_run(self):  # gemini F2
        times = [10.0, 20.0, 14.0, 15.0, 30.0]
        out = enforce_lyric_order(times, [False, True, True, False, False])
        values = merged(times, out)
        self.assertTrue(non_decreasing(values))
        self.assertTrue(all(out[k].forced for k in out if k == 3))

    def test_consecutive_forced_rows_strictly_increase(self):
        times = [10.0, 20.0, 5.0, 6.0, 7.0]
        out = enforce_lyric_order(times, [False] * 5)
        values = merged(times, out)
        self.assertTrue(all(b > a for a, b in zip(values[1:], values[2:])))
        self.assertTrue(all(item.forced for item in out.values()))

    def test_candidate_then_short_line_probe(self):  # claude-19 P2b
        times = [0, 10, 1, 2, 3, 20]
        out = enforce_lyric_order(
            times, [True] * 6, {2: {"a": 14.4}}, weights=[10, 10, 1, 10, 10, 10]
        )
        self.assertTrue(non_decreasing(merged(times, out)))

    def test_candidate_then_empty_pool_probe(self):  # gemini F1
        times = [10.0, 5.0, 6.0, 30.0]
        out = enforce_lyric_order(
            times, [False, True, True, False], {1: {"mms": 13.0}, 2: {}},
            weights=[1.0] * 4, silences=[(12.0, 29.9)],
        )
        self.assertTrue(non_decreasing(merged(times, out)))

    def test_nan_time_is_an_error_not_a_hang(self):
        with self.assertRaises(ValueError):
            enforce_lyric_order([10, float("nan"), 12, 13], [True] * 4)
        with self.assertRaises(ValueError):
            enforce_lyric_order([10, float("inf"), 12], [True] * 3)

    def test_tail_extrapolation_is_clamped_to_duration(self):
        times = [10, 20, 200, 30, 40, 50, 60, 70]
        out = enforce_lyric_order(times, [False, False, False] + [True] * 5, duration=205.0)
        values = merged(times, out)
        self.assertTrue(non_decreasing(values))
        self.assertLessEqual(max(values), 205.0)

    def test_random_property(self):
        rng = random.Random(20261119)
        for _ in range(4000):
            n = rng.randint(2, 12)
            times = [round(rng.uniform(0, 120), 2) for _ in range(n)]
            if rng.random() < 0.3:
                times.sort()
                times[rng.randrange(n)] = rng.uniform(0, 120)
            movable = [rng.random() < 0.6 for _ in range(n)]
            weights = [rng.randint(0, 40) for _ in range(n)] if rng.random() < 0.7 else None
            outputs = {
                k: {f"m{j}": rng.uniform(0, 130) for j in range(rng.randint(0, 5))}
                for k in range(n) if rng.random() < 0.7
            }
            silences = []
            for _ in range(rng.randint(0, 3)):
                start = rng.uniform(0, 120)
                silences.append((start, start + rng.uniform(0.8, 6)))
            duration = rng.uniform(60, 150) if rng.random() < 0.5 else None
            out = enforce_lyric_order(times, movable, outputs, weights, silences, duration)
            values = merged(times, out)
            self.assertTrue(
                non_decreasing(values),
                (times, movable, weights, outputs, silences, duration, values),
            )
            for k, item in out.items():
                self.assertTrue(math.isfinite(item.seconds))
                if not movable[k]:
                    self.assertTrue(item.forced)


class QuestionedOverrides(unittest.TestCase):
    TIMES = [10, 20, 200, 30, 40, 50, 60, 70]

    def test_override_that_pushes_many_rows_is_questioned(self):
        out = enforce_lyric_order(self.TIMES, [False, False, False] + [True] * 5)
        self.assertEqual(questioned_overrides(self.TIMES, {2}, out), [2])

    def test_override_that_pushes_one_row_stays(self):
        times = [10, 20, 25, 22, 40]
        out = enforce_lyric_order(times, [True] * 5)
        self.assertEqual(sorted(out), [3])
        self.assertEqual(questioned_overrides(times, {2}, out), [])

    def test_large_shift_is_questioned(self):
        times = [10, 20, 300, 30, 400]
        out = enforce_lyric_order(times, [True] * 5)
        self.assertEqual(questioned_overrides(times, {2}, out), [2])


class Thresholds(unittest.TestCase):
    def envelope(self, level, quiet_drop=30):
        # 2 s sound, 1 s deep silence, 2 s sound, at ``level`` dB.
        hop = mc.ONSET_HOP_SECONDS
        n = lambda s: int(round(s / hop))
        return [level] * n(2) + [level - quiet_drop] * n(1) + [level] * n(2)

    def test_onsets_follow_the_stem_level(self):
        for level in (-12.0, -25.0, -40.0):
            env = self.envelope(level)
            onsets = vocal_onsets(env)
            self.assertIn("gap", [tier for _, tier in onsets], level)
            self.assertEqual(len(vocal_silences(env)), 1, level)

    def test_flat_stem_has_no_onsets(self):
        env = [-20.0] * 200
        self.assertEqual(vocal_onsets(env), ())
        self.assertEqual(vocal_silences(env), ())

    def test_thresholds_dict_is_complete_and_recorded(self):
        table = mc.span_thresholds()
        for key in ("span_tau_seconds", "onset_gap_db_below_active", "order_max_pushed_rows"):
            self.assertIn(key, table)
        self.assertEqual(table["order_max_pushed_rows"], mc.ORDER_MAX_PUSHED_ROWS)


def _decisions(times, statuses, replaced=None):
    out = []
    for index, (seconds, status) in enumerate(zip(times, statuses)):
        before = None
        if replaced and index in replaced:
            before = SimpleNamespace(
                written_time=canonicalize_lrc_time(replaced[index]),
                candidate_id=f"p{index}", source="ctc-current",
            )
        out.append(SimpleNamespace(
            written_time=canonicalize_lrc_time(seconds), status=status,
            candidate=SimpleNamespace(candidate_id=f"c{index}"),
            replaced_candidate=before, selection_revision=1,
            timestamp_revision=1, timing_evidence_revision=1,
        ))
    return out


def _state(decisions):
    return SimpleNamespace(
        decisions=tuple(decisions),
        written_times=tuple(d.written_time for d in decisions),
        audits=(),
    )


def _fake_replace(obj, **changes):
    return SimpleNamespace(**{**vars(obj), **changes})


class OrderStageRuntime(unittest.TestCase):
    def run_stage(self, times, statuses, report, **namespace):
        state = _state(_decisions(times, statuses, report.pop("_before", None)))
        args = argparse.Namespace(**namespace)
        with mock.patch.object(asr_backends, "replace", _fake_replace), \
                mock.patch.object(asr_backends, "normalize_timing_candidate", lambda c, p: SimpleNamespace(candidate_revision="r")), \
                mock.patch.object(asr_backends, "RecoveryProvenance", lambda **kw: SimpleNamespace(**kw)), \
                mock.patch.object(asr_backends, "FinalTimingState", lambda **kw: SimpleNamespace(**kw)):
            return state, asr_backends._enforce_timing_order(state, report, None, args)

    def test_off_switch_changes_nothing(self):
        report = {}
        state, result = self.run_stage(
            [10, 20, 5, 30], ["provisional_unresolved"] * 4, report, order_enforcement="off"
        )
        self.assertIs(result, state)
        self.assertEqual(report["order_enforcement"]["status"], "skipped")
        self.assertEqual(report["order_enforcement"]["reason"], "disabled")

    def test_ordered_input_is_returned_untouched_without_decoding(self):
        report = {"ctc_audio_path": __file__}
        with mock.patch.object(asr_backends, "_stem_envelope_db", side_effect=AssertionError("decoded")):
            state, result = self.run_stage(
                [10, 20, 30], ["provisional_unresolved"] * 3, report, order_enforcement="on"
            )
        self.assertIs(result, state)
        self.assertEqual(report["order_enforcement"]["status"], "ordered")

    def test_violation_is_replaced_and_listed(self):
        report = {}
        state, result = self.run_stage(
            [10, 20, 5, 30], ["provisional_unresolved"] * 4, report, order_enforcement="on"
        )
        values = [d.written_time.seconds for d in result.decisions]
        self.assertTrue(non_decreasing(values))
        self.assertEqual(report["order_enforcement"]["entries"], [3])

    def test_span_off_reads_no_silences_and_decodes_nothing(self):
        report = {"ctc_audio_path": __file__}
        calls = []

        def fake_envelope(stem, diagnostic=None):
            calls.append(stem)
            return [-20.0] * 40

        with mock.patch.object(asr_backends, "_stem_envelope_db", fake_envelope):
            self.run_stage(
                [10, 20, 5, 30], ["provisional_unresolved"] * 4, report,
                order_enforcement="on", span_rescue="off",
            )
        self.assertEqual(calls, [])

    def test_many_pushed_rows_revert_the_override_and_flag_it(self):
        times = [10, 20, 200, 30, 40, 50, 60, 70]
        statuses = ["consensus_override" if i == 2 else "provisional_unresolved" for i in range(8)]
        report = {
            "_before": {2: 25.0},
            "multimodel_consensus": {"overrides": [{"entry_index": 2}]},
        }
        state, result = self.run_stage(times, statuses, report, order_enforcement="on")
        values = [d.written_time.seconds for d in result.decisions]
        self.assertTrue(non_decreasing(values))
        self.assertEqual(values[2], 25.0)
        self.assertEqual(values[3:], [30.0, 40.0, 50.0, 60.0, 70.0])
        self.assertEqual(report["order_enforcement"]["reverted_overrides"], [3])
        self.assertIn(3, report["order_enforcement"]["entries"])


class OutputGuard(unittest.TestCase):
    def report(self):
        return {
            "assignments": [
                {"entry": i, "timestamp": 1.0 * i, "unresolved_reason": ["earlier"]} for i in (1, 2, 3)
            ],
            "central_timing_state": [
                {"entry": i, "canonical_written_centiseconds": 100 * i, "lrc_tag": f"[00:0{i}.00]"}
                for i in (1, 2, 3)
            ],
            "final_self_check": {
                "flags_by_entry": {}, "flagged_entries": [], "flag_count_by_type": {},
            },
            "order_enforcement": {"entries": [], "status": "ordered"},
        }

    def test_ordered_times_pass_through(self):
        times = tuple(canonicalize_lrc_time(v) for v in (1.0, 2.0, 3.0))
        report = self.report()
        self.assertIs(auto_lrc._final_output_order_guard(report, times, None), times)
        self.assertNotIn("order_enforcement_output_guard", report)

    def test_forced_row_is_synced_flagged_and_summary_rerun(self):
        times = tuple(canonicalize_lrc_time(v) for v in (1.0, 3.0, 2.0))
        report = self.report()
        calls = []
        with mock.patch.object(auto_lrc, "update_report_confidence_metrics", lambda r, **k: calls.append("metrics")), \
                mock.patch.object(auto_lrc, "finalize_review_summary", lambda r: calls.append("summary")), \
                mock.patch.object(auto_lrc, "assert_report_review_contract", lambda r: calls.append("contract")):
            fixed = auto_lrc._final_output_order_guard(report, times, argparse.Namespace(order_enforcement="on"))
        self.assertEqual([t.seconds for t in fixed], [1.0, 3.0, 3.0])
        self.assertEqual(calls, ["metrics", "summary", "contract"])
        row = report["assignments"][2]
        self.assertEqual(row["timestamp"], 3.0)
        self.assertEqual(row["unresolved_reason"], ["earlier", "output-order-forced"])
        self.assertEqual(report["central_timing_state"][2]["canonical_written_centiseconds"], 300)
        self.assertEqual(report["final_self_check"]["flags_by_entry"]["3"], ["F3-order-replaced"])
        self.assertEqual(report["order_enforcement"]["entries"], [3])

    def test_off_switch_skips_the_guard(self):
        times = tuple(canonicalize_lrc_time(v) for v in (1.0, 3.0, 2.0))
        self.assertIs(
            auto_lrc._final_output_order_guard(self.report(), times, argparse.Namespace(order_enforcement="off")),
            times,
        )


class FlagClassification(unittest.TestCase):
    def test_new_flags_need_review(self):
        for flag in ("F3-span-rescued", "F3-order-replaced"):
            self.assertEqual(FINAL_LINE_TRUST_CLASSIFICATION[flag], "REVIEW")
            self.assertTrue(self_check_flags_require_review([flag]))


class SpanRuntime(unittest.TestCase):
    def state(self, times):
        return _state(_decisions(times, ["provisional_unresolved"] * len(times)))

    def test_off_records_disabled(self):
        report = {"multimodel_consensus": {"model_outputs": {"0": {"a": 1.0}}}}
        state = self.state([1, 2, 3])
        result = asr_backends._apply_span_rescue_runtime(
            state, report, [], argparse.Namespace(span_rescue="off")
        )
        self.assertIs(result, state)
        self.assertEqual(report["span_rescue"]["reason"], "disabled")

    def test_no_suspects_means_no_stem_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "v.wav"
            stem.write_bytes(b"x")
            report = {
                "ctc_audio_path": str(stem),
                "multimodel_consensus": {"model_outputs": {"0": {"a": 1.0}}},
            }
            entries = [SimpleNamespace(), SimpleNamespace(), SimpleNamespace()]
            with mock.patch.object(asr_backends, "_stem_envelope_db", side_effect=AssertionError("decoded")):
                asr_backends._apply_span_rescue_runtime(
                    self.state([1, 10, 20]), report, entries, argparse.Namespace(span_rescue="on")
                )
        self.assertEqual(report["span_rescue"]["reason"], "no-suspect-rows")
        self.assertIn("thresholds", report["span_rescue"])

    def test_decode_failure_is_recorded_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "v.wav"
            stem.write_bytes(b"x")
            asr_backends._ENVELOPE_CACHE.clear()
            diagnostic = {}
            import audio_features
            with mock.patch.object(audio_features, "decode_audio", side_effect=RuntimeError("boom")):
                self.assertEqual(asr_backends._stem_envelope_db(stem, diagnostic), [])
            self.assertIn("RuntimeError", diagnostic["envelope_error"])

    def test_span_window_gets_the_audio_duration(self):
        windows = mc.build_span_windows(
            [1.0, 2.0, 3.0], ["provisional_unresolved"] * 3, ["a", "b", "c"], {1: "cloud-outlier"},
            duration=9.0,
        )
        self.assertLessEqual(windows[0]["end"], 9.0)


class FrameSeconds(unittest.TestCase):
    def test_truncated_audio_keeps_the_true_stride(self):
        import multimodel_align as align
        # a 30 s window over 10 s of audio: 500 frames of 0.02 s, not 0.06 s
        self.assertAlmostEqual(align._frame_seconds(10 * align.SAMPLE_RATE, 500), 0.02)


if __name__ == "__main__":
    unittest.main()
