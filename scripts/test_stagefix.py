"""STAGEFIX: span rescue and order enforcement keep a written time that its own CTC and the models support.

The numbers are the stored model times of the CC2 reports (DF 22, 40, 70, 247, 248) and of the Choir 'S' Choir
bench (lines that the stages must still repair).
"""
import argparse
import copy
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import asr_backends
import auto_lrc
import central_commit
import multimodel_consensus as mc
from multimodel_consensus import (
    candidate_support,
    choose_span_decisions,
    choose_span_replacements,
    enforce_lyric_order,
    enforce_lyric_order_ex,
    order_row_supported,
    questioned_overrides,
)
from report_trust import FINAL_LINE_TRUST_CLASSIFICATION, self_check_flags_require_review
from runtime_base import canonicalize_lrc_time

EN_LV60 = "en-ctc:facebook/wav2vec2-large-960h-lv60-self:roman"
EN_XLSR = "en-ctc:jonatasgrosman/wav2vec2-large-xlsr-53-english:roman"
EN_TORCH = "en-ctc:torchaudio:roman"
JA = "ja-ctc:jonatasgrosman/wav2vec2-large-xlsr-53-japanese:native"
MMS = "mms"
MMS1B_ENG = "mms1b:eng:roman"
MMS1B_JPN = "mms1b:jpn:native"

_REPORT_FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "test_fixtures", "choir_guard_report_trimmed.json"
)


def span_case(written, target, models, prev=None, nxt=None, texts=None):
    """One span window: trusted row before, the suspect row ``target`` (index in ``written``), trusted row after."""
    prev_time = written[target - 1] if prev is None else prev
    next_time = written[target + 1] if nxt is None else nxt
    window = {
        "entry_index": target, "span": True, "start": prev_time - 0.3, "end": next_time + 4.0,
        "text_start_index": target - 1, "target_offset": 0,
        "line_indices": [target - 1, target, target + 1], "run": [target],
        "texts": texts or ["x" * 10] * 3,
    }
    outputs = {target: {name: [prev_time, value, next_time] for name, value in models.items()}}
    statuses = ["provisional_unresolved"] * len(written)
    return statuses, [window], outputs, {target: "cloud-outlier"}


def decide(written, target, models, onsets=(), support=None):
    statuses, windows, outputs, suspects = span_case(written, target, models)
    kwargs = {"onsets": list(onsets)}
    if support is not None:
        kwargs["written_support"] = support
    return choose_span_decisions(written, statuses, windows, outputs, suspects, **kwargs)


def replacements_only(written, target, models, onsets=()):
    """The stage output through the old entry point (no support information)."""
    statuses, windows, outputs, suspects = span_case(written, target, models)
    return choose_span_replacements(written, statuses, windows, outputs, suspects, onsets=list(onsets))


# DF 248 line 7 (index 6): written 89.59 is the CTC time and the reviewed time.
DF248_WRITTEN = [60.0, 65.0, 68.0, 70.0, 71.0, 71.91, 89.59, 108.9]
DF248_MODELS = {
    EN_LV60: 97.763, EN_XLSR: 88.638, EN_TORCH: 88.678, JA: 98.143,
    MMS: 89.339, MMS1B_ENG: 89.559, MMS1B_JPN: 97.743,
}
DF248_ONSETS = [(97.7, "gap")]

# DF 247 line 9 (index 8): written 143.26, every model and the onset say 138.75 (truth contested).
DF247_WRITTEN = [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 134.0, 143.26, 150.0]
DF247_MODELS = {
    EN_LV60: 138.799, EN_XLSR: 137.97, EN_TORCH: 138.819, JA: 138.779,
    MMS: 138.759, MMS1B_ENG: 138.759, MMS1B_JPN: 138.759,
}

# Choir 'S' Choir lines the stages must keep repairing (written time wrong, models right).
S13_6_WRITTEN = [30.0, 36.0, 40.0, 41.0, 42.0, 45.4, 50.0]
S13_6_MODELS = {
    JA: 34.09, EN_LV60: 44.55, EN_XLSR: 44.55, EN_TORCH: 44.61,
    MMS1B_ENG: 44.67, MMS: 45.41, MMS1B_JPN: 45.43,
}
S13_26_WRITTEN = [120.0, 125.0, 130.0, 135.0, 138.0, 140.0, 144.0, 150.0]
S13_26_MODELS = {
    EN_LV60: 139.39, EN_XLSR: 139.41, EN_TORCH: 142.89, MMS1B_ENG: 142.79,
    JA: 143.27, MMS: 144.03, MMS1B_JPN: 144.47,
}
S13_26_ONSETS = [(142.35, "gap")]
S13_40_WRITTEN = [220.0, 224.0, 228.0, 232.0, 235.0, 237.93, 250.0]
S13_40_MODELS = {
    EN_LV60: 236.39, MMS: 236.51, MMS1B_ENG: 236.63, EN_XLSR: 238.01,
    MMS1B_JPN: 238.01, EN_TORCH: 241.19, JA: 242.57,
}
S13_40_ONSETS = [(241.15, "step"), (241.5, "dip")]


class SpanKeepsSupportedWrittenTime(unittest.TestCase):
    def test_df248_line7_one_cloud_of_four_models_keeps_the_ctc_time(self):
        # 88.64/88.68 and 89.34/89.56 are 0.66 s apart: one cloud of four against three onset-seated models.
        self.assertEqual(replacements_only(DF248_WRITTEN, 6, DF248_MODELS, DF248_ONSETS), {})

    def test_df248_line7_is_listed_as_declined_for_review(self):
        replaced, declined = decide(DF248_WRITTEN, 6, DF248_MODELS, DF248_ONSETS)
        self.assertEqual(replaced, {})
        self.assertEqual(declined, {6: "written-supported"})

    def test_df248_line7_ctc_and_audio_check_agreeing_keep_it_even_without_the_cloud(self):
        models = {name: value for name, value in DF248_MODELS.items() if value > 90}
        replaced, declined = decide(DF248_WRITTEN, 6, models, DF248_ONSETS, support={6: True})
        self.assertEqual(replaced, {})
        self.assertEqual(declined, {6: "written-supported"})
        replaced, declined = decide(DF248_WRITTEN, 6, models, DF248_ONSETS, support={6: False})
        self.assertIn(6, replaced)
        self.assertEqual(declined, {})

    def test_written_cloud_chains_models_up_to_the_link_distance(self):
        cloud = mc._written_cloud({name: [0, value, 0][1] for name, value in DF248_MODELS.items()}, 89.59, 0.6)
        self.assertEqual(sorted(round(value, 2) for _, value in cloud), [88.64, 88.68, 89.34, 89.56])
        short = mc._written_cloud(S13_6_MODELS, 45.4, 0.6)
        self.assertEqual(sorted(round(value, 2) for _, value in short), [45.41, 45.43])

    def test_df247_line9_unsupported_written_time_is_still_rescued_and_flagged_by_the_stage(self):
        replaced, declined = decide(DF247_WRITTEN, 8, DF247_MODELS, [(138.75, "gap")], support={8: False})
        self.assertAlmostEqual(replaced[8].seconds, 138.77, delta=0.05)
        self.assertEqual(replaced[8].old_seconds, 143.26)
        self.assertEqual(declined, {})
        self.assertEqual(FINAL_LINE_TRUST_CLASSIFICATION["F3-span-rescued"], "REVIEW")


class ChoirRepairsStillHappen(unittest.TestCase):
    def check(self, written, target, models, onsets, expected):
        for support in (None, {target: False}):
            replaced, declined = decide(written, target, models, onsets, support=support)
            self.assertIn(target, replaced, support)
            self.assertAlmostEqual(replaced[target].seconds, expected, delta=0.02)
            self.assertEqual(declined, {})

    def test_s13_line6_four_model_cloud_beside_a_two_model_ctc_pair(self):
        self.check(S13_6_WRITTEN, 5, S13_6_MODELS, [(43.45, "dip")], 44.61)

    def test_s13_line26_onset_seated_cluster_beside_the_ctc_side(self):
        self.check(S13_26_WRITTEN, 6, S13_26_MODELS, S13_26_ONSETS, 142.89)

    def test_s13_line40_single_model_at_an_onset_beats_the_ctc_pair(self):
        self.check(S13_40_WRITTEN, 5, S13_40_MODELS, S13_40_ONSETS, 241.5)


class OrderKeepsSupportedRows(unittest.TestCase):
    DF70_TIMES = [112.0, 117.32, 115.05, 118.73]
    DF70_MODELS = {2: {f"m{i}": value for i, value in enumerate([114.9, 114.92, 115.02, 115.04, 115.08, 115.1, 115.1])}}

    def test_df70_line15_models_and_ctc_agree_so_the_row_is_not_pushed(self):
        movable = [False, True, True, True]
        # the old entry point with no support information pushes it (the base behaviour)
        self.assertIn(2, enforce_lyric_order(self.DF70_TIMES, movable, self.DF70_MODELS))
        supported = [
            order_row_supported(
                self.DF70_TIMES[i], [("ctc-current", self.DF70_TIMES[i])], self.DF70_MODELS.get(i, {}).values()
            )
            for i in range(4)
        ]
        self.assertEqual(supported, [False, False, True, False])
        replaced, declined = enforce_lyric_order_ex(self.DF70_TIMES, movable, self.DF70_MODELS, None, (), None, supported)
        self.assertEqual((replaced, declined), ({}, [2]))

    def test_df70_line14_override_is_not_reverted_its_earlier_time_has_no_support(self):
        # 14's ctc-current is 106.71 with no second source and no model near it; reviewed time is the override's 117.32
        prior = candidate_support(106.71, [("ctc-current", 106.71), ("ctc-nearby-phonetic-peak", 106.57)])
        self.assertFalse(prior)
        replaced, declined = enforce_lyric_order_ex(
            self.DF70_TIMES, [False, True, True, True], None, None, (), None, [False, False, True, False]
        )
        self.assertEqual(questioned_overrides(self.DF70_TIMES, {1}, replaced, declined, {1: prior}), [])

    def test_df40_line46_is_kept_and_line45_stays_because_its_ctc_time_is_unsupported(self):
        times = [119.0, 123.175, 122.73, 124.0]
        models = {2: {f"m{i}": v for i, v in enumerate([122.72, 122.73, 122.73, 122.78, 124.06, 125.12, 126.08])}}
        supported = [order_row_supported(t, [("ctc-current", t)], models.get(i, {}).values()) for i, t in enumerate(times)]
        self.assertEqual(supported, [False, False, True, False])
        replaced, declined = enforce_lyric_order_ex(times, [True] * 4, models, None, (), None, supported)
        self.assertEqual((replaced, declined), ({}, [2]))
        prior = candidate_support(120.27, [("ctc-current", 120.27), ("ctc-opening-local-retry", 119.49)])
        self.assertFalse(prior)
        self.assertEqual(questioned_overrides(times, {1}, replaced, declined, {1: prior}), [])

    def test_df22_line2_override_is_reverted_when_its_ctc_time_is_supported(self):
        times = [2.0, 7.41, 5.82, 9.5]
        models = {2: {f"m{i}": v for i, v in enumerate([5.36, 5.38, 5.82, 5.82, 5.82, 5.84, 5.84])}}
        supported = [order_row_supported(t, [("ctc-current", t)], models.get(i, {}).values()) for i, t in enumerate(times)]
        replaced, declined = enforce_lyric_order_ex(times, [True] * 4, models, None, (), None, supported)
        self.assertEqual((replaced, declined), ({}, [2]))
        prior = candidate_support(4.9, [
            ("ctc-current", 4.9), ("ctc-local-window", 4.9), ("ctc-local-window-wide", 4.9),
            ("ctc-first-token-posterior", 4.82),
        ])
        self.assertTrue(prior)
        self.assertEqual(questioned_overrides(times, {1}, replaced, declined, {1: prior}), [1])

    def test_a_pushed_row_without_support_is_still_pushed(self):
        times = [10, 20, 5, 30]
        replaced, declined = enforce_lyric_order_ex(times, [True] * 4, None, None, (), None, [False] * 4)
        self.assertIn(2, replaced)
        self.assertEqual(declined, [])

    def test_support_needs_the_ctc_time_and_three_models(self):
        near = [114.9, 115.0, 115.1]
        self.assertTrue(order_row_supported(115.05, [("ctc-current", 115.05)], near))
        self.assertFalse(order_row_supported(115.05, [("ctc-current", 115.05)], near[:2]))
        self.assertFalse(order_row_supported(115.05, [("ctc-current", 117.0)], near))
        self.assertFalse(order_row_supported(115.05, [("audio-validated-current", 115.05)], near))

    def test_supported_cardinality_is_checked(self):
        with self.assertRaises(ValueError):
            enforce_lyric_order_ex([1, 2, 3], [True] * 3, None, None, (), None, [True])


def _candidate(source, seconds, cid):
    return SimpleNamespace(source=source, written_time=canonicalize_lrc_time(seconds), candidate_id=cid)


def _decision(index, seconds, source, status="provisional_unresolved", rejected=(), replaced=None):
    return SimpleNamespace(
        written_time=canonicalize_lrc_time(seconds), status=status,
        candidate=_candidate(source, seconds, f"c{index}"),
        rejected_candidates=tuple(SimpleNamespace(candidate=_candidate(s, t, f"r{index}{n}")) for n, (s, t) in enumerate(rejected)),
        replaced_candidate=_candidate(*replaced, f"p{index}") if replaced else None,
        selection_revision=1, timestamp_revision=1, timing_evidence_revision=1,
    )


def _fake_replace(obj, **changes):
    return SimpleNamespace(**{**vars(obj), **changes})


def run_order_stage(decisions, report):
    state = SimpleNamespace(
        decisions=tuple(decisions), written_times=tuple(d.written_time for d in decisions), audits=()
    )
    args = argparse.Namespace(order_enforcement="on", span_rescue="on")
    with mock.patch.object(asr_backends, "replace", _fake_replace), \
            mock.patch.object(asr_backends, "normalize_timing_candidate", lambda c, p: SimpleNamespace(candidate_revision="r")), \
            mock.patch.object(asr_backends, "RecoveryProvenance", lambda **kw: SimpleNamespace(**kw)), \
            mock.patch.object(asr_backends, "FinalTimingState", lambda **kw: SimpleNamespace(**kw)):
        return asr_backends._enforce_timing_order(state, report, None, args)


class OrderRuntime(unittest.TestCase):
    def test_df70_supported_row_stays_and_is_listed_as_declined(self):
        models = {"2": {f"m{i}": v for i, v in enumerate([114.9, 114.92, 115.02, 115.04, 115.08, 115.1, 115.1])}}
        decisions = [
            _decision(0, 112.0, "ctc-current"),
            _decision(1, 117.32, "multi-model-consensus", replaced=("ctc-current", 106.71)),
            _decision(2, 115.05, "ctc-current", rejected=[("audio-validated-current", 115.05)]),
            _decision(3, 118.73, "ctc-current"),
        ]
        report = {"multimodel_consensus": {"model_outputs": models, "overrides": [{"entry_index": 1}]}}
        result = run_order_stage(decisions, report)
        self.assertEqual([d.written_time.seconds for d in result.decisions], [112.0, 117.32, 115.05, 118.73])
        self.assertEqual(report["order_enforcement"]["declined_entries"], [3])
        self.assertEqual(report["order_enforcement"]["entries"], [])
        self.assertEqual(report["order_enforcement"]["reverted_overrides"], [])

    def test_df22_wrong_override_is_reverted_and_the_supported_row_stays(self):
        models = {"2": {f"m{i}": v for i, v in enumerate([5.36, 5.38, 5.82, 5.82, 5.82, 5.84, 5.84])}}
        decisions = [
            _decision(0, 2.0, "ctc-current"),
            _decision(1, 7.41, "multi-model-consensus", replaced=("ctc-current", 4.9),
                      rejected=[("ctc-local-window", 4.9), ("ctc-local-window-wide", 4.9)]),
            _decision(2, 5.82, "ctc-current", rejected=[("audio-validated-current", 5.82)]),
            _decision(3, 9.5, "ctc-current"),
        ]
        report = {"multimodel_consensus": {"model_outputs": models, "overrides": [{"entry_index": 1}]}}
        result = run_order_stage(decisions, report)
        self.assertEqual([d.written_time.seconds for d in result.decisions], [2.0, 4.9, 5.82, 9.5])
        self.assertEqual(report["order_enforcement"]["reverted_overrides"], [2])
        self.assertEqual(report["order_enforcement"]["declined_entries"], [])
        # the reverted row displaces the consensus candidate back to its ctc-current: one ctc-current stays
        # in the row (a third candidate stacked on the consensus row made R2 skip the song, exit 3)
        self.assertEqual(result.decisions[1].replaced_candidate.source, "ctc-current")
        self.assertEqual(result.decisions[1].candidate.source, "order-enforcement")

    def test_a_row_without_model_support_is_pushed_as_before(self):
        decisions = [_decision(i, t, "ctc-current") for i, t in enumerate([10, 20, 5, 30])]
        report = {}
        result = run_order_stage(decisions, report)
        values = [d.written_time.seconds for d in result.decisions]
        self.assertTrue(all(b >= a for a, b in zip(values, values[1:])))
        self.assertEqual(report["order_enforcement"]["entries"], [3])
        self.assertEqual(report["order_enforcement"]["declined_entries"], [])


class SpanRuntimeAndFlags(unittest.TestCase):
    def test_decision_candidates_collects_selected_displaced_and_rejected(self):
        decision = _decision(0, 5.0, "span-rescue", rejected=[("audio-validated-current", 4.9)], replaced=("ctc-current", 4.9))
        self.assertEqual(
            asr_backends._decision_candidates(decision),
            [("span-rescue", 5.0), ("ctc-current", 4.9), ("audio-validated-current", 4.9)],
        )

    def test_new_flags_need_review(self):
        for flag in ("F3-span-declined", "F3-order-declined"):
            self.assertEqual(FINAL_LINE_TRUST_CLASSIFICATION[flag], "REVIEW")
            self.assertTrue(self_check_flags_require_review([flag]))

    def test_self_check_flags_declined_rows(self):
        n = 4
        entries = [SimpleNamespace(lines=[f"line {i}"], alignment_text=f"line {i}") for i in range(n)]
        times = [10.0, 20.0, 30.0, 40.0]
        state = SimpleNamespace(decisions=[
            SimpleNamespace(written_time=canonicalize_lrc_time(t), candidate=SimpleNamespace(source="ctc-current"))
            for t in times
        ])
        report = {
            "assignments": [{"entry": i + 1} for i in range(n)],
            "order_enforcement": {"entries": [], "declined_entries": [3]},
            "span_rescue": {"entries": [], "declined_entries": [2]},
        }
        check = central_commit.compute_final_timing_self_check(report, state, entries)
        self.assertIn("F3-span-declined", check["flags_by_entry"]["2"])
        self.assertIn("F3-order-declined", check["flags_by_entry"]["3"])
        self.assertNotIn("1", check["flags_by_entry"])

    def test_thresholds_are_recorded(self):
        table = mc.span_thresholds()
        for key in ("span_link_seconds", "span_cloud_max_seconds", "span_support_min_models",
                    "order_support_models", "order_support_tol_seconds"):
            self.assertIn(key, table)


class OutputGuardKeepsDeclinedRows(unittest.TestCase):
    def report(self):
        with open(_REPORT_FIXTURE, encoding="utf-8") as handle:
            return copy.deepcopy(json.load(handle))

    def test_declined_row_is_not_forced_to_its_predecessor(self):
        report = self.report()
        times = [canonicalize_lrc_time(a["timestamp"]) for a in report["assignments"]]
        times[5] = canonicalize_lrc_time(times[4].seconds - 1.0)
        report["order_enforcement"] = {"entries": [], "status": "ordered", "declined_entries": [6]}
        fixed = auto_lrc._final_output_order_guard(report, tuple(times), argparse.Namespace(order_enforcement="on"))
        self.assertEqual([t.seconds for t in fixed], [t.seconds for t in times])
        self.assertNotIn("order_enforcement_output_guard", report)

    def test_other_backward_rows_are_still_forced(self):
        report = self.report()
        times = [canonicalize_lrc_time(a["timestamp"]) for a in report["assignments"]]
        times[5] = canonicalize_lrc_time(times[4].seconds - 1.0)
        report["order_enforcement"] = {"entries": [], "status": "ordered", "declined_entries": [9]}
        fixed = auto_lrc._final_output_order_guard(report, tuple(times), argparse.Namespace(order_enforcement="on"))
        self.assertEqual(fixed[5].seconds, times[4].seconds)


if __name__ == "__main__":
    unittest.main()
