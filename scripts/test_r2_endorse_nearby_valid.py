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

    def test_trusted_lines_never_drop_below_pre_r2_baseline(self) -> None:
        # Guard: a line trusted without the reviewer arbiter at time T must
        # still be trusted at T with it (R2 may only add trust, never demote).
        shapes = {
            "equal-time valid": (12.0, [("ctc-local-window", 12.0)]),
            "reentry equal-time": (12.0, [("ctc-vocal-activity-reentry", 12.0)]),
            "within delta": (12.0, [("ctc-local-window", 12.0 + 0.5 * auto_lrc.RAW_CTC_CONSENSUS_MAX_DELTA_SECONDS)]),
        }
        for name, (current_time, others) in shapes.items():
            with self.subTest(shape=name):
                candidates = [self.current(current_time)] + [
                    HELPER.candidate(source, time) for source, time in others
                ]
                baseline = auto_lrc.select_timing_decision(
                    entry_index=0, candidates=tuple(candidates),
                    previous_candidate=None, selection_revision=1,
                )
                after = decide(candidates, current_time)
                if baseline.status == "selected_valid":
                    self.assertEqual(after.status, "selected_valid")
                    self.assertEqual(
                        after.candidate.written_time.centiseconds,
                        baseline.candidate.written_time.centiseconds,
                    )


if __name__ == "__main__":
    unittest.main()
