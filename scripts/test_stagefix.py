"""STAGEFIX-RULE: a written time that two sources support is never rewritten by span rescue or order enforcement.

Supported = at least two distinct sources (model families, plus the row's own CTC time: ctc-current and
audio-validated-current are one source) within the consensus tolerance TAU_SECONDS of the written time.
A supported row keeps its time; the stage's proposal is stored as a suggestion and the row is flagged for review.

The numbers are the stored model times of the CC2 reports (DF 22, 40, 70, 247, 248) and of the Choir 'S' Choir bench.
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
import review_presentation
import review_server
from multimodel_consensus import (
    choose_span_decisions,
    choose_span_replacements,
    is_supported,
    written_time_support,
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


def span_case(written, target, models):
    """One span window: trusted row before, the suspect row ``target`` (index in ``written``), trusted row after."""
    prev_time, next_time = written[target - 1], written[target + 1]
    window = {
        "entry_index": target, "span": True, "start": prev_time - 0.3, "end": next_time + 4.0,
        "text_start_index": target - 1, "target_offset": 0,
        "line_indices": [target - 1, target, target + 1], "run": [target],
        "texts": ["x" * 10] * 3,
    }
    outputs = {target: {name: [prev_time, value, next_time] for name, value in models.items()}}
    statuses = ["provisional_unresolved"] * len(written)
    return statuses, [window], outputs, {target: "cloud-outlier"}


def decide(written, target, models, onsets=(), ctc=None):
    """(replacements, suggestions); ``ctc`` = times of the row's own ctc-current / audio-validated-current candidates."""
    statuses, windows, outputs, suspects = span_case(written, target, models)
    return choose_span_decisions(
        written, statuses, windows, outputs, suspects, onsets=list(onsets),
        ctc_times={target: ctc if ctc is not None else [written[target]]},
    )


def replacements_only(written, target, models, onsets=()):
    statuses, windows, outputs, suspects = span_case(written, target, models)
    return choose_span_replacements(written, statuses, windows, outputs, suspects, onsets=list(onsets))


# DF 248 line 7 (index 6): written 89.59 is the CTC time (ctc-current + audio-validated-current) and the reviewed time.
DF248_WRITTEN = [60.0, 65.0, 68.0, 70.0, 71.0, 71.91, 89.59, 108.9]
DF248_MODELS = {
    EN_LV60: 97.763, EN_XLSR: 88.638, EN_TORCH: 88.678, JA: 98.143,
    MMS: 89.339, MMS1B_ENG: 89.559, MMS1B_JPN: 97.743,
}
DF248_ONSETS = [(97.7, "gap")]

# DF 247 line 9 (index 8): written 143.26 (a ctc-local-window-wide time, no model near it), every model says 138.75.
DF247_WRITTEN = [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 134.0, 143.26, 150.0]
DF247_MODELS = {
    EN_LV60: 138.799, EN_XLSR: 137.97, EN_TORCH: 138.819, JA: 138.779,
    MMS: 138.759, MMS1B_ENG: 138.759, MMS1B_JPN: 138.759,
}

# Choir 'S' Choir, repaired lines whose written time has no support (still rewritten).
S13_25_WRITTEN = [120.0, 126.0, 132.44, 138.71, 144.0, 150.0]
S13_25_MODELS = {MMS1B_JPN: 134.22, MMS: 134.90, MMS1B_ENG: 134.90, EN_LV60: 135.24, EN_TORCH: 135.26, JA: 137.09}
S13_25_ONSETS = [(139.55, "step")]
S13_30_WRITTEN = [150.0, 156.0, 161.81, 165.19, 174.59, 180.0]
S13_30_MODELS = {EN_LV60: 168.25, MMS: 168.23, MMS1B_ENG: 168.23, MMS1B_JPN: 168.23, EN_TORCH: 168.25, JA: 168.31}

# CONFLICT lines: repaired on the dev set, but the written CTC time is supported by this definition
# (a model family within 0.10 s plus the row's own CTC time), so the rule stops repairing them.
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


class SupportDefinition(unittest.TestCase):
    def test_tolerance_is_the_consensus_tau(self):
        self.assertEqual(mc.TAU_SECONDS, 0.10)

    def test_two_families_within_tau_support(self):
        models = {EN_LV60: 10.05, EN_XLSR: 10.08, MMS: 10.10, JA: 10.3}
        # en-ctc counts once (two variants), mms is the second family, ja-ctc is out of tolerance
        self.assertEqual(written_time_support(10.0, models), ("en-ctc", "mms"))
        self.assertTrue(is_supported(10.0, models))

    def test_two_variants_of_one_family_are_one_source(self):
        self.assertFalse(is_supported(10.0, {EN_LV60: 10.0, EN_XLSR: 10.01}))

    def test_ctc_current_and_audio_validated_current_are_one_source(self):
        self.assertEqual(written_time_support(10.0, {}, [10.0, 10.0]), ("ctc-current",))
        self.assertFalse(is_supported(10.0, {}, [10.0, 10.0]))

    def test_ctc_plus_one_model_family_is_supported(self):
        self.assertTrue(is_supported(10.0, {MMS: 10.07}, [10.0]))
        self.assertFalse(is_supported(10.0, {MMS: 10.12}, [10.0]))

    def test_no_threshold_was_added_or_changed(self):
        table = mc.span_thresholds()
        for key in ("span_link_seconds", "span_cloud_max_seconds", "span_support_min_models",
                    "order_support_models", "order_support_tol_seconds", "support_candidate_tol_seconds"):
            self.assertNotIn(key, table)
        self.assertEqual(table["span_tau_seconds"], 0.60)


class SpanKeepsSupportedWrittenTime(unittest.TestCase):
    def test_df248_line7_is_kept_and_the_proposal_becomes_a_suggestion(self):
        replaced, suggested = decide(DF248_WRITTEN, 6, DF248_MODELS, DF248_ONSETS, ctc=[89.59, 89.59])
        self.assertEqual(replaced, {})
        self.assertAlmostEqual(suggested[6].seconds, 97.76, delta=0.03)
        self.assertEqual(suggested[6].old_seconds, 89.59)

    def test_df248_line7_without_support_it_is_rewritten_as_in_v1_10(self):
        replaced, suggested = decide(DF248_WRITTEN, 6, DF248_MODELS, DF248_ONSETS, ctc=[])
        self.assertAlmostEqual(replaced[6].seconds, 97.76, delta=0.03)
        self.assertEqual(suggested, {})
        old = replacements_only(DF248_WRITTEN, 6, DF248_MODELS, DF248_ONSETS)
        self.assertEqual(old[6].seconds, replaced[6].seconds)

    def test_df247_line9_is_unsupported_and_still_rescued_for_review(self):
        replaced, suggested = decide(DF247_WRITTEN, 8, DF247_MODELS, [(138.75, "gap")], ctc=[])
        self.assertAlmostEqual(replaced[8].seconds, 138.77, delta=0.05)
        self.assertEqual(replaced[8].old_seconds, 143.26)
        self.assertEqual(suggested, {})
        self.assertEqual(FINAL_LINE_TRUST_CLASSIFICATION["F3-span-rescued"], "REVIEW")

    def test_the_old_entry_point_returns_only_replacements(self):
        self.assertEqual(sorted(replacements_only(DF248_WRITTEN, 6, DF248_MODELS, DF248_ONSETS)), [6])


class UnsupportedChoirLinesAreStillRepaired(unittest.TestCase):
    def check(self, written, target, models, onsets, expected):
        replaced, suggested = decide(written, target, models, onsets)
        self.assertIn(target, replaced)
        self.assertAlmostEqual(replaced[target].seconds, expected, delta=0.03)
        self.assertEqual(suggested, {})

    def test_s13_line25_cloud_against_a_ctc_time_no_model_supports(self):
        self.check(S13_25_WRITTEN, 3, S13_25_MODELS, S13_25_ONSETS, 134.9)

    def test_s13_line30_six_models_agree_against_the_ctc_time(self):
        self.check(S13_30_WRITTEN, 3, S13_30_MODELS, [], 168.24)


class ConflictChoirLinesAreSupportedSoKept(unittest.TestCase):
    """The rule, applied as defined, stops repairing these dev-set lines (reported as a conflict, not bent)."""

    def check(self, written, target, models, onsets):
        replaced, suggested = decide(written, target, models, onsets)
        self.assertEqual(replaced, {})
        self.assertIn(target, suggested)

    def test_s13_line6(self):
        self.check(S13_6_WRITTEN, 5, S13_6_MODELS, [(43.45, "dip")])

    def test_s13_line26(self):
        self.check(S13_26_WRITTEN, 6, S13_26_MODELS, S13_26_ONSETS)

    def test_s13_line40(self):
        self.check(S13_40_WRITTEN, 5, S13_40_MODELS, S13_40_ONSETS)


def _candidate(source, seconds, cid):
    return SimpleNamespace(source=source, written_time=canonicalize_lrc_time(seconds), candidate_id=cid)


def _decision(index, seconds, source, status="provisional_unresolved", rejected=(), replaced=None):
    return SimpleNamespace(
        written_time=canonicalize_lrc_time(seconds), status=status,
        candidate=_candidate(source, seconds, f"c{index}"),
        rejected_candidates=tuple(
            SimpleNamespace(candidate=_candidate(s, t, f"r{index}{n}")) for n, (s, t) in enumerate(rejected)
        ),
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


def models_of(values):
    return dict(zip([EN_LV60, EN_XLSR, EN_TORCH, JA, MMS, MMS1B_ENG, MMS1B_JPN], values))


# first-pass model times of the pushed row, as stored in the CC2 reports
DF70_15 = models_of([115.099, 115.079, 115.099, 114.899, 115.039, 115.019, 114.919])
DF22_3 = models_of([5.384, 5.824, 5.844, 5.824, 5.824, 5.364, 5.844])
DF40_46 = models_of([124.056, 125.117, 122.775, 122.735, 122.715, 126.078, 122.735])


class OrderKeepsSupportedRows(unittest.TestCase):
    def run_case(self, times, models, overridden_prior):
        decisions = [_decision(0, times[0], "ctc-current", status="selected_valid"),
                     _decision(1, times[1], "multi-model-consensus", replaced=("ctc-current", overridden_prior)),
                     _decision(2, times[2], "ctc-current", rejected=[("audio-validated-current", times[2])]),
                     _decision(3, times[3], "ctc-current")]
        report = {"multimodel_consensus": {"model_outputs": {"2": models}, "overrides": [{"entry_index": 1}]}}
        return run_order_stage(decisions, report), report

    def check_kept(self, times, models, prior, proposed_min):
        result, report = self.run_case(times, models, prior)
        self.assertEqual([d.written_time.seconds for d in result.decisions], times)
        stage = report["order_enforcement"]
        self.assertEqual(stage["entries"], [])
        self.assertEqual(stage["reverted_overrides"], [])
        self.assertEqual(stage["suggested_entries"], [3])
        self.assertGreaterEqual(stage["suggestions"][0]["suggested_seconds"], proposed_min)
        self.assertEqual(stage["suggestions"][0]["kept_seconds"], times[2])

    def test_df70_line15_is_kept(self):
        self.check_kept([99.31, 117.32, 115.05, 118.73], DF70_15, 106.71, 117.0)

    def test_df22_line3_is_kept_and_the_predecessor_override_is_not_reverted(self):
        self.check_kept([0.84, 7.41, 5.82, 13.0], DF22_3, 4.9, 7.4)

    def test_df40_line46_is_kept(self):
        self.check_kept([117.83, 123.17, 122.73, 125.23], DF40_46, 120.27, 123.1)

    def test_supported_row_written_time_equals_the_stage_off_output(self):
        times = [0.84, 7.41, 5.82, 13.0]
        result, _ = self.run_case(times, DF22_3, 4.9)
        off_decisions = [_decision(i, t, "ctc-current") for i, t in enumerate(times)]
        off_report = {}
        with mock.patch.object(asr_backends, "replace", _fake_replace):
            off = asr_backends._enforce_timing_order(
                SimpleNamespace(decisions=tuple(off_decisions), written_times=(), audits=()),
                off_report, None, argparse.Namespace(order_enforcement="off", span_rescue="on"),
            )
        self.assertEqual(
            [d.written_time.seconds for d in result.decisions], [d.written_time.seconds for d in off.decisions]
        )

    def test_a_row_with_only_its_ctc_time_is_pushed_as_before(self):
        # Choir s13 lines 33/34: their CTC times agree with no model
        decisions = [_decision(i, t, "ctc-current") for i, t in enumerate([180.0, 171.33, 173.35, 190.0])]
        report = {}
        result = run_order_stage(decisions, report)
        values = [d.written_time.seconds for d in result.decisions]
        self.assertTrue(all(b >= a for a, b in zip(values, values[1:])))
        self.assertEqual(report["order_enforcement"]["entries"], [2, 3])
        self.assertEqual(report["order_enforcement"]["suggested_entries"], [])

    def test_the_base_entry_point_still_pushes_every_violator(self):
        replaced = mc.enforce_lyric_order([99.31, 117.32, 115.05, 118.73], [True] * 4, {2: DF70_15})
        self.assertIn(2, replaced)
        applied, suggested = mc.split_supported(replaced, [False, False, True, False])
        self.assertEqual((applied, sorted(suggested)), ({}, [2]))


class FlagsAndReviewPage(unittest.TestCase):
    def test_new_flags_need_review(self):
        for flag in ("F3-span-suggested", "F3-order-suggested"):
            self.assertEqual(FINAL_LINE_TRUST_CLASSIFICATION[flag], "REVIEW")
            self.assertTrue(self_check_flags_require_review([flag]))

    def test_self_check_flags_suggested_rows(self):
        n = 4
        entries = [SimpleNamespace(lines=[f"line {i}"], alignment_text=f"line {i}") for i in range(n)]
        times = [10.0, 20.0, 30.0, 40.0]
        state = SimpleNamespace(decisions=[
            SimpleNamespace(written_time=canonicalize_lrc_time(t), candidate=SimpleNamespace(source="ctc-current"))
            for t in times
        ])
        report = {
            "assignments": [{"entry": i + 1} for i in range(n)],
            "order_enforcement": {"entries": [], "suggested_entries": [3]},
            "span_rescue": {"entries": [], "suggested_entries": [2]},
        }
        check = central_commit.compute_final_timing_self_check(report, state, entries)
        self.assertIn("F3-span-suggested", check["flags_by_entry"]["2"])
        self.assertIn("F3-order-suggested", check["flags_by_entry"]["3"])
        self.assertNotIn("1", check["flags_by_entry"])

    def test_suggestion_text_names_the_time_and_says_nothing_was_changed(self):
        detail = review_presentation.reason_detail(
            ["F3-span-suggested"], suggested_seconds=97.76,
        )
        self.assertEqual(detail["kind"], review_presentation.KIND_DETECTED)
        self.assertEqual(detail["text"], "建議時間 01:37.76，原時間有模型支持，未自動修改。")

    def test_suggested_line_is_never_low_risk_even_when_every_source_agrees(self):
        assignment = {
            "candidates": [{"source": f"s{i}", "time": 89.59, "score": 1.0} for i in range(7)],
        }
        self.assertEqual(review_presentation.classify_risk(assignment, ["review-required"], 8959)[0], "low")
        self.assertEqual(
            review_presentation.classify_risk(assignment, ["F3-span-suggested"], 8959), ("normal", "stage-suggestion")
        )
        self.assertEqual(
            review_presentation.classify_risk(assignment, ["F3-order-suggested"], 8959), ("normal", "stage-suggestion")
        )

    def test_server_reads_the_suggested_time_from_the_stage_report(self):
        report = {
            "span_rescue": {"suggestions": [{"entry": 7, "suggested_seconds": 97.763}]},
            "order_enforcement": {"suggestions": [{"entry": 15, "suggested_seconds": 117.67}]},
        }
        self.assertEqual(review_server._stage_suggestion(report, 7), 97.763)
        self.assertEqual(review_server._stage_suggestion(report, 15), 117.67)
        self.assertIsNone(review_server._stage_suggestion(report, 3))

    def test_page_labels_the_suggestion_codes_and_ranks_them_as_stage_moves(self):
        page_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_page", "index.html")
        with open(page_path, encoding="utf-8") as handle:
            page = handle.read()
        for code in ("F3-span-suggested", "F3-order-suggested"):
            self.assertIn("'%s':'" % code, page)
            self.assertIn("'%s'" % code, page.split("const MOVED_CODES", 1)[1].split("\n", 1)[0])
        self.assertIn("未自動修改", page)


class OutputGuardKeepsSuggestedRows(unittest.TestCase):
    def report(self):
        with open(_REPORT_FIXTURE, encoding="utf-8") as handle:
            return copy.deepcopy(json.load(handle))

    def test_suggested_row_is_not_forced_to_its_predecessor(self):
        report = self.report()
        times = [canonicalize_lrc_time(a["timestamp"]) for a in report["assignments"]]
        times[5] = canonicalize_lrc_time(times[4].seconds - 1.0)
        report["order_enforcement"] = {"entries": [], "status": "ordered", "suggested_entries": [6]}
        fixed = auto_lrc._final_output_order_guard(report, tuple(times), argparse.Namespace(order_enforcement="on"))
        self.assertEqual([t.seconds for t in fixed], [t.seconds for t in times])
        self.assertNotIn("order_enforcement_output_guard", report)

    def test_other_backward_rows_are_still_forced(self):
        report = self.report()
        times = [canonicalize_lrc_time(a["timestamp"]) for a in report["assignments"]]
        times[5] = canonicalize_lrc_time(times[4].seconds - 1.0)
        report["order_enforcement"] = {"entries": [], "status": "ordered", "suggested_entries": [9]}
        fixed = auto_lrc._final_output_order_guard(report, tuple(times), argparse.Namespace(order_enforcement="on"))
        self.assertEqual(fixed[5].seconds, times[4].seconds)


if __name__ == "__main__":
    unittest.main()
