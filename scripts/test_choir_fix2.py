"""CHOIR-FIX2: strict stride, tail clamp, unmocked output guard, reverted-override mark, span-off rule."""
import argparse
import copy
import glob
import json
import math
import os
import random
import unittest
from unittest import mock

import asr_backends
import auto_lrc
from multimodel_consensus import enforce_lyric_order
from runtime_base import canonicalize_lrc_time
import test_choir_fix1 as fix1
from test_choir_fix1 import merged, non_decreasing

_REPORT_GLOB = os.environ.get(
    "LRC_CHOIR_FIX2_REPORT_GLOB",
    r"F:\_RuntimePrompt\LRC15\CHOIR1_20261119\fix1\bench\s01\reports_final\*.align-report.json",
)


class StrictStride(unittest.TestCase):
    def test_strict_window_keeps_the_requested_window_stride(self):
        import multimodel_align as align
        row = {"stem": "x"}  # not a span window
        # 30 s requested, 10 s decoded, 500 frames: the old stride is kept
        self.assertAlmostEqual(
            align._frame_seconds(10 * align.SAMPLE_RATE, 500, row, 100.0, 130.0), 30.0 / 500
        )

    def test_span_window_uses_the_decoded_samples(self):
        import multimodel_align as align
        row = {"span": True}
        self.assertAlmostEqual(
            align._frame_seconds(10 * align.SAMPLE_RATE, 500, row, 100.0, 130.0), 0.02
        )


class TailRowsStayInsideTheAudio(unittest.TestCase):
    def test_reviewer_probe_r5(self):
        times = [10, 59.99, 50, 51, 52]
        out = enforce_lyric_order(times, [False, False, False, False, False], duration=60.0)
        values = merged(times, out)
        self.assertTrue(non_decreasing(values))
        self.assertLessEqual(max(values), 60.0)
        self.assertTrue(all(b > a for a, b in zip(values[:2], values[1:3])))

    def test_floor_on_the_end_keeps_order_without_passing_it(self):
        times = [10, 60.0, 50, 51]
        values = merged(times, enforce_lyric_order(times, [False] * 4, duration=60.0))
        self.assertTrue(non_decreasing(values))
        self.assertLessEqual(max(values), 60.0)

    def test_property_with_duration(self):
        rng = random.Random(20261119)
        for _ in range(6000):
            n = rng.randint(2, 12)
            times = [round(rng.uniform(0, 120), 2) for _ in range(n)]
            if rng.random() < 0.5:
                times.sort()
                times[rng.randrange(n)] = rng.uniform(0, 120)
            movable = [rng.random() < 0.5 for _ in range(n)]
            weights = [rng.randint(0, 40) for _ in range(n)] if rng.random() < 0.5 else None
            duration = max(times) + rng.choice([0.0, 0.02, 0.5, 5.0])
            values = merged(times, enforce_lyric_order(times, movable, None, weights, (), duration))
            self.assertTrue(non_decreasing(values), (times, movable, duration, values))
            self.assertLessEqual(max(values), duration + 1e-9, (times, movable, duration, values))


@unittest.skipUnless(glob.glob(_REPORT_GLOB), "bench report not available")
class UnmockedOutputGuard(unittest.TestCase):
    def test_forced_row_stays_review_required_and_contract_passes(self):
        with open(glob.glob(_REPORT_GLOB)[0], encoding="utf-8") as handle:
            report = copy.deepcopy(json.load(handle))
        times = [canonicalize_lrc_time(a["timestamp"]) for a in report["assignments"]]
        times[5] = canonicalize_lrc_time(times[4].seconds - 1.0)
        before = report["assignments"][5].get("review_required")
        fixed = auto_lrc._final_output_order_guard(
            report, tuple(times), argparse.Namespace(order_enforcement="on")
        )
        self.assertEqual(fixed[5].seconds, times[4].seconds)
        row = report["assignments"][5]
        self.assertIn("F3-order-replaced", row["self_check_flags"])
        self.assertTrue(row["review_required"], before)
        self.assertIn("final-self-check", row["review_reason_classes"])
        self.assertEqual(row["verification_status"], "review-required")
        self.assertTrue(report["review_required"])
        auto_lrc.assert_report_review_contract(report)  # raises when the report is inconsistent
        self.assertEqual(row["timestamp"], fixed[5].seconds)
        self.assertEqual(report["central_timing_state"][5]["canonical_written_centiseconds"], fixed[5].centiseconds)


class RevertedOverrideAndSpanOff(unittest.TestCase):
    TIMES = [10, 20, 200, 30, 40, 50, 60, 70]

    def run_stage(self, span_rescue):
        report = {
            "_before": {2: 25.0},
            "multimodel_consensus": {"overrides": [{"entry_index": 2}]},
        }
        statuses = ["consensus_override" if i == 2 else "provisional_unresolved" for i in range(8)]
        runner = fix1.OrderStageRuntime("test_off_switch_changes_nothing")
        _, result = runner.run_stage(
            self.TIMES, statuses, report, order_enforcement="on", span_rescue=span_rescue
        )
        return report, [d.written_time.seconds for d in result.decisions]

    def test_reverted_override_is_marked_in_the_consensus_block(self):
        report, values = self.run_stage("on")
        self.assertEqual(values[2], 25.0)
        self.assertTrue(report["multimodel_consensus"]["overrides"][0]["reverted_by_order_stage"])

    def test_span_off_keeps_the_override(self):
        report, values = self.run_stage("off")
        self.assertEqual(values[2], 200)
        self.assertEqual(report["order_enforcement"]["reverted_overrides"], [])
        self.assertNotIn("reverted_by_order_stage", report["multimodel_consensus"]["overrides"][0])
        self.assertTrue(fix1.non_decreasing(values))


if __name__ == "__main__":
    unittest.main()
