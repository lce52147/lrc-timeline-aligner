"""STAGEFIX-ORDERONLY: a written time that two sources support is never moved by order enforcement (span rescue is v1.11).

Supported = at least two distinct sources (model families, plus the row's own CTC time: ctc-current and
audio-validated-current are one source) within the consensus tolerance TAU_SECONDS of the written time.
A supported row keeps its time; the order stage's proposal is stored as a suggestion and the row is flagged for review.

The numbers are the stored model times of the CC2 reports (DF 22, 40, 70).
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

    def test_span_rescue_is_the_v1_11_function(self):
        self.assertFalse(hasattr(mc, "choose_span_decisions"))
        self.assertFalse(hasattr(asr_backends, "choose_span_decisions"))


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
        flag = "F3-order-suggested"
        self.assertEqual(FINAL_LINE_TRUST_CLASSIFICATION[flag], "REVIEW")
        self.assertTrue(self_check_flags_require_review([flag]))
        self.assertNotIn("F3-span-suggested", FINAL_LINE_TRUST_CLASSIFICATION)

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
        }
        check = central_commit.compute_final_timing_self_check(report, state, entries)
        self.assertIn("F3-order-suggested", check["flags_by_entry"]["3"])
        self.assertNotIn("1", check["flags_by_entry"])

    def test_suggestion_text_names_the_time_and_says_nothing_was_changed(self):
        detail = review_presentation.reason_detail(
            ["F3-order-suggested"], suggested_seconds=97.76,
        )
        self.assertEqual(detail["kind"], review_presentation.KIND_DETECTED)
        self.assertEqual(detail["text"], "建議時間 01:37.76，原時間有模型支持，未自動修改。")

    def test_suggested_line_is_never_low_risk_even_when_every_source_agrees(self):
        assignment = {
            "candidates": [{"source": f"s{i}", "time": 89.59, "score": 1.0} for i in range(7)],
        }
        self.assertEqual(review_presentation.classify_risk(assignment, ["review-required"], 8959)[0], "low")
        self.assertEqual(
            review_presentation.classify_risk(assignment, ["F3-order-suggested"], 8959), ("normal", "stage-suggestion")
        )

    def test_server_reads_the_suggested_time_from_the_stage_report(self):
        report = {
            "order_enforcement": {"suggestions": [{"entry": 15, "suggested_seconds": 117.67}]},
        }
        self.assertEqual(review_server._stage_suggestion(report, 15), 117.67)
        self.assertIsNone(review_server._stage_suggestion(report, 3))

    def test_page_labels_the_suggestion_codes_and_ranks_them_as_stage_moves(self):
        page_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_page", "index.html")
        with open(page_path, encoding="utf-8") as handle:
            page = handle.read()
        for code in ("F3-order-suggested",):
            self.assertIn("'%s':'" % code, page)
            self.assertIn("'%s'" % code, page.split("const MOVED_CODES", 1)[1].split("\n", 1)[0])
        self.assertNotIn("F3-span-suggested", page)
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


class RevfixOverrideInterplay(unittest.TestCase):
    """questioned_overrides decides on every violator (applied or suggested), as v1.12.2 did."""

    def stage(self, times, override_row, replaced_seconds, support, off=False):
        decisions = []
        for index, seconds in enumerate(times):
            if index == override_row:
                decisions.append(_decision(index, seconds, "multi-model-consensus", replaced=("ctc-current", replaced_seconds)))
            else:
                decisions.append(_decision(index, seconds, "ctc-current"))
        report = {"multimodel_consensus": {
            "model_outputs": {str(k): v for k, v in support.items()}, "overrides": [{"entry_index": override_row}],
        }}
        if off:  # v1.12.2: nothing is ever supported
            with mock.patch.object(asr_backends, "is_supported", lambda *a, **k: False):
                result = run_order_stage(decisions, report)
        else:
            result = run_order_stage(decisions, report)
        return [d.written_time.seconds for d in result.decisions], report["order_enforcement"]

    def test_pure_functions_probe_a_and_b_match_v1_12_2(self):
        for times, row, supported_row in (([10, 20, 15, 16, 17, 18, 30], 1, 3), ([30, 25, 21, 22, 23, 40], 1, 1)):
            found = mc.enforce_lyric_order([float(t) for t in times], [True] * len(times), None)
            supported = [i == supported_row and i in found for i in range(len(times))]
            applied, suggested = mc.split_supported(found, supported)
            base = mc.questioned_overrides(times, {row}, found)
            self.assertEqual(mc.questioned_overrides(times, {row}, {**applied, **suggested}), base)
            self.assertIn(supported_row, suggested if supported_row in found else {supported_row: 0})

    def test_probe_a_override_row_is_reverted_as_in_v1_12_2(self):
        times = [10.0, 20.0, 15.0, 16.0, 17.0, 18.0, 30.0]
        support = {3: {MMS: 16.02, JA: 16.05}}
        got, stage = self.stage(times, 1, 11.0, support)
        base, base_stage = self.stage(times, 1, 11.0, support, off=True)
        self.assertEqual(base_stage["reverted_overrides"], [2])
        self.assertEqual(stage["reverted_overrides"], [2])
        self.assertEqual(got, base)
        self.assertEqual(stage["entries"] + stage["suggested_entries"], base_stage["entries"])
        self.assertFalse(set(stage["entries"]) & set(stage["suggested_entries"]))

    def test_probe_b_supported_override_row_is_kept_not_reverted_and_not_moved(self):
        times = [30.0, 25.0, 21.0, 22.0, 23.0, 40.0]
        support = {1: {MMS: 25.02, JA: 25.05}}
        got, stage = self.stage(times, 1, 12.0, support)
        base, base_stage = self.stage(times, 1, 12.0, support, off=True)
        self.assertEqual(base_stage["reverted_overrides"], [])
        self.assertEqual(stage["reverted_overrides"], [])
        self.assertEqual(got[1], 25.0)
        self.assertEqual(stage["suggested_entries"], [2])
        self.assertNotIn(2, stage["entries"])
        for index in (0, 2, 3, 4, 5):
            self.assertEqual(got[index], base[index])

    def test_a_reverted_row_is_never_both_applied_and_suggested(self):
        # the revert puts row 1 back below its predecessor; if that makes it a supported violator it is placed
        # as v1.12.2 placed it (applied), not listed as a suggestion as well
        times = [10.0, 20.0, 15.0, 16.0, 17.0, 18.0, 30.0]
        support = {1: {MMS: 6.02, JA: 6.05}, 3: {MMS: 16.02, JA: 16.05}}
        got, stage = self.stage(times, 1, 6.0, support)
        self.assertFalse(set(stage["entries"]) & set(stage["suggested_entries"]))


class RevfixSegmentRollback(unittest.TestCase):
    def times(self, seconds):
        return tuple(canonicalize_lrc_time(value) for value in seconds)

    def report(self, kept=(), status="SEGMENT_CURRENT"):
        return {"segment_skeleton_status": {"status": status}, "order_enforcement": {"suggested_entries": list(kept)}}

    def test_default_skeleton_is_segment_and_the_launchers_do_not_pass_it(self):
        self.assertEqual(auto_lrc.build_parser().parse_args(["x.flac"]).skeleton, "segment")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "align-lrc.ps1"), encoding="utf-8") as handle:
            self.assertNotIn("--skeleton", handle.read())

    def test_a_kept_row_alone_is_no_rollback(self):
        from runtime_base import segment_postcentral_nonmonotonic
        written = self.times([10.0, 20.0, 15.0, 21.0])
        self.assertEqual(segment_postcentral_nonmonotonic(self.report(kept=[3]), written), ())

    def test_a_backward_row_that_is_not_kept_still_rolls_back(self):
        from runtime_base import segment_postcentral_nonmonotonic
        written = self.times([10.0, 20.0, 15.0, 21.0, 18.0])
        self.assertEqual(segment_postcentral_nonmonotonic(self.report(kept=[3]), written), (5,))
        self.assertEqual(segment_postcentral_nonmonotonic(self.report(kept=[]), written), (3, 5))
        self.assertEqual(segment_postcentral_nonmonotonic(self.report(kept=[4]), written), (3, 5))

    def test_old_reports_and_other_statuses_are_unchanged(self):
        from runtime_base import segment_postcentral_nonmonotonic
        written = self.times([10.0, 20.0, 15.0])
        old = {"segment_skeleton_status": {"status": "SEGMENT_CURRENT"}, "order_enforcement": {"entries": []}}
        self.assertEqual(segment_postcentral_nonmonotonic(old, written), (3,))
        self.assertEqual(segment_postcentral_nonmonotonic({"segment_skeleton_status": {"status": "SEGMENT_CURRENT"}}, written), (3,))
        self.assertEqual(segment_postcentral_nonmonotonic(self.report(status="FALLBACK_CTC"), written), ())


class RevfixStartLead(unittest.TestCase):
    """Production lead 100 ms with a kept row: it gets its own lead, every other row what v1.12.2 gave."""

    def run_lead(self, seconds, suggestions=None):
        from lyrics_io import apply_line_start_lead
        report = {"assignments": [{} for _ in seconds]}
        if suggestions is not None:
            report["order_enforcement"] = {"suggestions": suggestions}
        out = apply_line_start_lead(report, tuple(canonicalize_lrc_time(s) for s in seconds), 100)
        return [t.centiseconds for t in out], report

    def case(self, kept_written, proposal, after, with_cs=True):
        item = {"entry": 3, "kept_seconds": kept_written, "suggested_seconds": proposal}
        if with_cs:
            item["suggested_centiseconds"] = canonicalize_lrc_time(proposal).centiseconds
        branch, report = self.run_lead([10.0, 20.0, kept_written, after, 30.0], [item])
        base, _ = self.run_lead([10.0, 20.0, proposal, after, 30.0])
        return branch, base, report

    def test_kept_row_gets_its_plain_lead_and_the_row_after_is_what_base_gave(self):
        for after in (20.05, 20.06, 20.10, 20.30, 21.0):
            for with_cs in (True, False):
                branch, base, report = self.case(15.0, 20.05, after, with_cs)
                self.assertEqual(branch[2], 1500 - 10, after)
                self.assertEqual(report["assignments"][2]["start_lead_ms"], 100)
                for index in (0, 1, 3, 4):
                    self.assertEqual(branch[index], base[index], (after, index))

    def test_without_the_fix_the_floor_would_have_been_the_kept_time(self):
        branch, base, _ = self.case(15.0, 20.05, 20.05)
        self.assertEqual(base[3], 1996)  # v1.12.2 clamped the row against the moved row
        self.assertEqual(branch[3], 1996)

    def test_no_kept_rows_is_the_unchanged_function(self):
        branch, _ = self.run_lead([10.0, 10.05, 10.08, 30.0], [])
        base, _ = self.run_lead([10.0, 10.05, 10.08, 30.0])
        self.assertEqual(branch, base)

    def test_kept_row_near_zero_is_not_negative(self):
        branch, _ = self.run_lead([0.0, 7.41, 0.05, 13.0], [{"entry": 3, "suggested_seconds": 7.74}])
        self.assertEqual(branch[2], 0)


class RevfixNits(unittest.TestCase):
    def test_suggested_text_rounds_to_whole_centiseconds_first(self):
        text = review_presentation.suggested_text
        self.assertIn("01:00.00", text(59.996))
        self.assertNotIn("00:60", text(59.996))
        self.assertIn("01:37.76", text(97.76))
        self.assertIn("00:00.00", text(-3.0))

    def test_suggested_text_survives_nan_inf_and_junk(self):
        for value in (float("nan"), float("inf"), float("-inf"), None, "x", [], {}):
            self.assertEqual(review_presentation.suggested_text(value), "原時間有模型支持，未自動修改，請聽確認。")

    def test_old_report_without_suggestions_is_safe(self):
        for stage in ({"entries": [], "status": "ordered"}, {"suggestions": None}, None, "x"):
            report = {"order_enforcement": stage}
            self.assertIsNone(review_server._stage_suggestion(report, 3))
        self.assertIsNone(review_server._stage_suggestion({}, 3))
        detail = review_presentation.reason_detail(["F3-order-suggested"], suggested_seconds=None)
        self.assertEqual(detail["kind"], review_presentation.KIND_DETECTED)
        self.assertEqual(detail["text"], "原時間有模型支持，未自動修改，請聽確認。")
        from lyrics_io import _kept_order_rows
        self.assertEqual(_kept_order_rows({"order_enforcement": {"entries": []}}), {})


if __name__ == "__main__":
    unittest.main()
