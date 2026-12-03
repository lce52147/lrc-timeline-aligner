from __future__ import annotations

import unittest

import auto_lrc
import test_core_v14_consensus

HELPER = test_core_v14_consensus.V142CentralConsensusRegressionTests()


def evidence(current_seconds: float) -> dict[str, object]:
    return {
        "expected_current_seconds": current_seconds,
        "reviewer_times": {"HUBP": current_seconds},
        "offsets": {"HUBP": 0.0},
        "reviewers": ["HUBP"],
        "required_agreements": 1,
    }


def decide(candidates, current_seconds: float):
    return auto_lrc.select_timing_decision(
        entry_index=0,
        candidates=tuple(candidates),
        previous_candidate=None,
        selection_revision=1,
        arbiter_mode="reviewer-validity",
        reviewer_evidence=evidence(current_seconds),
    )


class ReviewerEndorsementNearbyValidTests(unittest.TestCase):
    def current(self, seconds: float):
        return HELPER.candidate("ctc-current", seconds, current=True, independent=False)

    def test_current_is_invalid_without_endorsement(self) -> None:
        current = self.current(12.0)
        evaluation = auto_lrc.evaluate_timing_candidate(current)
        self.assertFalse(evaluation.valid)

    def test_equal_time_valid_candidate_wins_and_stays_trusted(self) -> None:
        for source in ("ctc-local-window", "ctc-vocal-activity-reentry"):
            with self.subTest(source=source):
                current = self.current(12.0)
                valid = HELPER.candidate(source, 12.0)
                self.assertTrue(auto_lrc.evaluate_timing_candidate(valid).valid)
                decision = decide([current, valid], 12.0)
                self.assertEqual(decision.status, "selected_valid")
                self.assertEqual(decision.candidate.candidate_id, valid.candidate_id)

    def test_endorsement_without_nearby_valid_candidate_is_unchanged(self) -> None:
        current = self.current(12.0)
        far = HELPER.candidate("ctc-local-window", 20.0)
        with_far = decide([current, far], 12.0)
        alone = decide([current], 12.0)
        for decision in (with_far, alone):
            self.assertEqual(decision.candidate.candidate_id, current.candidate_id)
        self.assertEqual(alone.status, with_far.status)

    def baseline(self, candidates):
        return auto_lrc.select_timing_decision(
            entry_index=0, candidates=tuple(candidates),
            previous_candidate=None, selection_revision=1,
        )

    def test_trusted_lines_never_drop_below_pre_r2_baseline(self) -> None:
        # Guard: a line selected_valid without the reviewer arbiter must stay
        # selected_valid at the same time AND on the same candidate with it
        # (R2 may only add trust, never demote or move a line).
        delta = auto_lrc.RAW_CTC_CONSENSUS_MAX_DELTA_SECONDS
        shapes = {
            "equal-time valid": (12.0, [("ctc-local-window", 12.0, 0.9)]),
            "reentry equal-time": (12.0, [("ctc-vocal-activity-reentry", 12.0, 0.9)]),
            "within delta": (12.0, [("ctc-local-window", 12.0 + 0.5 * delta, 0.9)]),
            "exactly delta above": (2.0, [("ctc-local-window", 2.18, 0.9)]),
            "exactly delta below": (12.0, [("ctc-local-window", 11.82, 0.9)]),
            "near wins over far reentry": (12.0, [
                ("ctc-local-window", 12.0, 0.9), ("ctc-vocal-activity-reentry", 14.0, 0.5)]),
            "near wins over far window 20": (12.0, [
                ("ctc-local-window", 12.0, 0.9), ("ctc-local-window-b", 20.0, 0.5)]),
        }
        for name, (current_time, others) in shapes.items():
            with self.subTest(shape=name):
                candidates = [self.current(current_time)] + [
                    HELPER.candidate(source, time, confidence=confidence)
                    for source, time, confidence in others
                ]
                baseline = self.baseline(candidates)
                self.assertEqual(baseline.status, "selected_valid")
                after = decide(candidates, current_time)
                self.assertEqual(after.status, "selected_valid")
                self.assertEqual(after.candidate.candidate_id, baseline.candidate.candidate_id)
                self.assertEqual(
                    after.candidate.written_time.centiseconds,
                    baseline.candidate.written_time.centiseconds,
                )

    def test_far_valid_candidate_does_not_displace_endorsed_current(self) -> None:
        # claude-22/27 F1: invalid current 12.0 endorsed by the reviewer, an
        # equal-time valid candidate and a far valid one.  The result must be
        # the base result: selected_valid at 12.00.  When the nearby candidate
        # dominates the far one it wins (time kept), otherwise the endorsed
        # current stays.
        for far_source in (
            "ctc-vocal-activity-reentry", "raw-asr-fusion", "whisperx-onset",
            "ctc-local-window-b",
        ):
            for far_time in (14.0, 20.0):
                for near_confidence, far_confidence in ((0.9, 0.9), (0.5, 0.9), (0.9, 0.5)):
                    with self.subTest(
                        far=far_source, time=far_time,
                        conf=(near_confidence, far_confidence),
                    ):
                        current = self.current(12.0)
                        near = HELPER.candidate(
                            "ctc-local-window", 12.0, confidence=near_confidence)
                        far = HELPER.candidate(
                            far_source, far_time, confidence=far_confidence)
                        decision = decide([current, near, far], 12.0)
                        self.assertEqual(decision.status, "selected_valid")
                        self.assertEqual(decision.candidate.written_time.centiseconds, 1200)
                        self.assertIn(
                            decision.candidate.candidate_id,
                            {current.candidate_id, near.candidate_id},
                        )
                        if near_confidence < far_confidence:
                            self.assertEqual(
                                decision.candidate.candidate_id, current.candidate_id)

    def test_delta_boundary_is_exact_in_centiseconds(self) -> None:
        # Exactly 0.18 s apart is "within delta" in both directions however the
        # floats round; 0.19 s is not (the endorsed current stays).
        for current_time, other_time in (
            (2.00, 2.18), (3.21, 3.39), (11.82, 12.00), (12.00, 11.82),
            (2.18, 2.00), (3.39, 3.21),
        ):
            with self.subTest(pair=(current_time, other_time)):
                current = self.current(current_time)
                other = HELPER.candidate("ctc-local-window", other_time)
                decision = decide([current, other], current_time)
                self.assertEqual(decision.status, "selected_valid")
                self.assertEqual(decision.candidate.candidate_id, other.candidate_id)
        for current_time, other_time in (
            (2.00, 2.19), (3.21, 3.40), (11.81, 12.00), (12.00, 11.81),
        ):
            with self.subTest(pair=(current_time, other_time)):
                current = self.current(current_time)
                other = HELPER.candidate("ctc-local-window", other_time)
                decision = decide([current, other], current_time)
                self.assertEqual(decision.status, "selected_valid")
                self.assertEqual(decision.candidate.candidate_id, current.candidate_id)


if __name__ == "__main__":
    unittest.main()
