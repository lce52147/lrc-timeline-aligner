from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import auto_lrc
from auto_lrc import apply_line_start_lead, canonicalize_lrc_time, resolve_start_lead_ms


def _report(starts_s, ends_s=None):
    rows = []
    for index, start in enumerate(starts_s, 1):
        cw = canonicalize_lrc_time(start)
        row = {
            "entry": index,
            "chosen_time": cw.seconds,
            "timestamp": cw.seconds,
            "canonical_written_centiseconds": cw.centiseconds,
            "lrc_tag": cw.lrc_tag,
            "candidate_timestamps": {"output": cw.seconds},
            "candidate_provenance": {"canonical_written_centiseconds": cw.centiseconds},
        }
        if ends_s and ends_s[index - 1] is not None:
            row["ctc_token_spans"] = [{"char": "a", "start": start, "end": ends_s[index - 1], "score": 1.0}]
        rows.append(row)
    return {
        "assignments": rows,
        "central_timing_state": [
            {"entry": r["entry"], "timestamp": r["timestamp"],
             "canonical_written_centiseconds": r["canonical_written_centiseconds"]}
            for r in rows
        ],
    }


def _apply(starts, ends=None, lead=100):
    report = _report(starts, ends)
    times = tuple(canonicalize_lrc_time(s) for s in starts)
    return report, apply_line_start_lead(report, times, lead)


class StartLeadTests(unittest.TestCase):
    def test_plain_lead_moves_every_line_100ms(self):
        report, out = _apply([10.0, 20.0, 30.0], [12.0, 22.0, 32.0])
        self.assertEqual([t.centiseconds for t in out], [990, 1990, 2990])
        self.assertEqual([r["start_lead_ms"] for r in report["assignments"]], [100, 100, 100])

    def test_clamps_at_previous_new_start_plus_one_cs(self):
        # previous new start is 9.90, so the second line (10.00) may go no earlier than 9.91
        report, out = _apply([10.0, 10.0], [12.0, 14.0])
        self.assertEqual([t.centiseconds for t in out], [990, 991])
        self.assertEqual(report["assignments"][1]["start_lead_ms"], 90)
        self.assertEqual(report["start_lead_lines_clamped"], 1)
        _report_, out = _apply([10.0, 10.05])
        self.assertEqual([t.centiseconds for t in out], [990, 995])

    def test_fully_blocked_row_is_counted_as_clamped(self):
        report, out = _apply([0.0, 0.0])
        self.assertEqual([t.centiseconds for t in out], [0, 0])
        self.assertEqual(report["start_lead_lines_moved"], 0)
        self.assertEqual(report["start_lead_lines_clamped"], 2)

    def test_previous_spans_after_current_start_do_not_block_the_lead(self):
        # previous line's spans end 1.9 s after the current line starts (bad spans)
        report, out = _apply([10.0, 12.0], [13.9, 14.0])
        self.assertEqual(out[1].centiseconds, 1190)
        self.assertEqual(report["assignments"][1]["start_lead_ms"], 100)
        self.assertEqual(report["start_lead_lines_clamped"], 0)
        _report_, out = _apply([10.0, 11.0], [20.0, 25.0])
        self.assertEqual(out[1].centiseconds, 1090)

    def test_without_end_uses_previous_tag_plus_one_cs(self):
        report, out = _apply([10.0, 10.0])
        self.assertEqual(out[0].centiseconds, 990)
        self.assertEqual(out[1].centiseconds, 990 + 1)

    def test_zero_floor(self):
        report, out = _apply([0.04, 5.0], [1.0, 6.0])
        self.assertEqual(out[0].centiseconds, 0)
        self.assertEqual(report["assignments"][0]["start_lead_ms"], 40)

    def test_report_matches_lrc_tag_everywhere(self):
        report, out = _apply([10.0, 20.0], [12.0, 22.0])
        for index, written in enumerate(out):
            row = report["assignments"][index]
            self.assertEqual(row["lrc_tag"], written.lrc_tag)
            self.assertEqual(row["canonical_written_centiseconds"], written.centiseconds)
            self.assertEqual(row["chosen_time"], written.seconds)
            self.assertEqual(row["candidate_timestamps"]["output"], written.seconds)
            self.assertEqual(row["candidate_provenance"]["canonical_written_centiseconds"], written.centiseconds)
            central = report["central_timing_state"][index]
            self.assertEqual(central["canonical_written_centiseconds"], written.centiseconds)
            self.assertEqual(central["timestamp"], written.seconds)
        self.assertTrue(report["start_lead_applied"])

    def test_lead_zero_is_identity(self):
        report, out = _apply([10.0, 20.0], [12.0, 22.0], lead=0)
        self.assertEqual([t.centiseconds for t in out], [1000, 2000])
        self.assertFalse(report["start_lead_applied"])

    def test_clamped_count_compares_with_quantised_lead(self):
        for lead, moved_ms in ((104, 100), (105, 100), (100, 100)):
            report, out = _apply([10.0, 20.0, 30.0], lead=lead)
            self.assertEqual([r["start_lead_ms"] for r in report["assignments"]], [moved_ms] * 3, lead)
            self.assertEqual(report["start_lead_lines_moved"], 3, lead)
            self.assertEqual(report["start_lead_lines_clamped"], 0, lead)
        report, out = _apply([10.0, 20.0], lead=4)
        self.assertEqual([t.centiseconds for t in out], [1000, 2000])
        self.assertFalse(report["start_lead_applied"])

    def test_resolve_cli_env_default(self):
        with mock.patch.dict(os.environ, {"LRC_START_LEAD_MS": "60"}):
            self.assertEqual(resolve_start_lead_ms(None), 60)
            self.assertEqual(resolve_start_lead_ms(30), 30)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LRC_START_LEAD_MS", None)
            self.assertEqual(resolve_start_lead_ms(None), 100)
            self.assertEqual(resolve_start_lead_ms(0), 0)
            self.assertEqual(resolve_start_lead_ms(-50), 0)

    def test_resolve_env_values(self):
        cases = {"0": 0, "-50": 0, " 0 ": 0, "0.04": 0, "off": 0, "false": 0, "no": 0,
                 "nan": 0, "inf": 0, "": 100, "  ": 100, "60": 60}
        for raw, expected in cases.items():
            with mock.patch.dict(os.environ, {"LRC_START_LEAD_MS": raw}):
                self.assertEqual(resolve_start_lead_ms(None), expected, repr(raw))
        with mock.patch.dict(os.environ, {"LRC_START_LEAD_MS": "off"}):
            self.assertEqual(resolve_start_lead_ms(70), 70)


class ReviewCandidateLeadTests(unittest.TestCase):
    def test_candidates_shift_with_the_applied_lead(self):
        import review_server

        assignment = {
            "start_lead_ms": 100,
            "candidates": [{"time": 10.0, "source": "ctc-current", "score": 0.9}],
        }
        # written tag is 9.90 (10.00 - lead): the candidate must read 9.90 too, i.e. match "current".
        candidates, _extra = review_server._candidate_rows(assignment, 990, 990)
        self.assertEqual({row["cs"] for row in candidates}, {990})
        legacy = {"candidates": [{"time": 10.0, "source": "ctc-current", "score": 0.9}]}
        candidates, _extra = review_server._candidate_rows(legacy, 1000, 1000)
        self.assertEqual({row["cs"] for row in candidates}, {1000})


class RetrofitTests(unittest.TestCase):
    def _plan(self, written_s, tags_s, manual=(), lines=None, lead_ms=100):
        import apply_start_lead

        written_cs = [int(round(v * 100)) for v in written_s]
        report = {"output_path": "x.lrc", "assignments": [{"canonical_written_centiseconds": cs} for cs in written_cs]}
        body = lines or [f"line{n}" for n in range(len(tags_s))]
        lrc = ["[ti:t]", "[00:00.00]title"] + [
            f"[{int(v // 60):02d}:{v % 60:05.2f}]{text}" for v, text in zip(tags_s, body)
        ]
        with tempfile.TemporaryDirectory() as folder:
            lrc_path = Path(folder) / "x.lrc"
            lrc_path.write_text("\n".join(lrc) + "\n", encoding="utf-8")
            report["output_path"] = str(lrc_path)
            report_path = Path(folder) / "x.align-report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with mock.patch.object(apply_start_lead, "manual_entries", return_value=set(manual)):
                return apply_start_lead.plan_song(report_path, {}, lead_ms)

    @staticmethod
    def _moves(row):
        return [(number, new_cs) for number, _indexes, new_cs in row["plan"]]

    def test_plain_retrofit_moves_every_line(self):
        row = self._plan([5.0, 10.0], [5.0, 10.0])
        self.assertEqual(self._moves(row), [(1, 490), (2, 990)])

    def test_hand_set_previous_line_floors_the_next_move(self):
        # line 2 was moved by hand to 11.95: line 3 (12.00) may only go to 11.96, never before it
        row = self._plan([5.0, 10.0, 12.0], [5.0, 11.95, 12.0])
        self.assertEqual(self._moves(row), [(1, 490), (3, 1196)])
        self.assertEqual(row["moves"], [100, 40])
        self.assertEqual(row["skipped_manual"], 1)
        # hand-set one cs before line 3: no room at all, the move is skipped
        row = self._plan([5.0, 10.0, 12.0], [5.0, 11.99, 12.0])
        self.assertEqual(self._moves(row), [(1, 490)])

    def test_change_decision_line_keeps_its_tag_and_floors_the_next(self):
        row = self._plan([10.0, 10.05], [10.0, 10.05], manual={1})
        self.assertEqual(self._moves(row), [(2, 1001)])  # not before the kept 10.00 + 1 cs
        self.assertEqual(row["moves"], [40])
        row = self._plan([10.0, 10.5], [10.0, 10.5], manual={1})
        self.assertEqual(self._moves(row), [(2, 1040)])
        row = self._plan([10.0, 10.01], [10.0, 10.01], manual={1})
        self.assertEqual(self._moves(row), [])

    def test_clamped_move_records_the_applied_lead(self):
        row = self._plan([10.0, 10.0], [10.0, 10.0])
        self.assertEqual(self._moves(row), [(1, 990), (2, 991)])
        self.assertEqual(row["moves"], [100, 90])

    def test_identical_written_times_get_one_line_each(self):
        row = self._plan([5.0, 10.0, 10.0, 15.0], [5.0, 10.0, 10.0, 15.0])
        self.assertEqual(self._moves(row), [(1, 490), (2, 990), (3, 991), (4, 1490)])
        self.assertEqual([i for _n, i, _c in row["plan"]], [[2], [3], [4], [5]])

    def test_identical_written_times_with_multi_line_entry_skip_the_song(self):
        row = self._plan([5.0, 10.0, 10.0, 15.0], [5.0, 10.0, 10.0, 10.0, 15.0])
        self.assertEqual(row["moves"], [])
        self.assertTrue(row["action"].startswith("skip: entries with identical written times"))

    def test_multi_line_entry_with_unique_time_still_moves_together(self):
        row = self._plan([5.0, 10.0], [5.0, 10.0, 10.0])
        self.assertEqual(self._moves(row), [(1, 490), (2, 990)])
        self.assertEqual([i for _n, i, _c in row["plan"]], [[2], [3, 4]])

    def test_non_positive_lead_is_disabled_and_writes_nothing(self):
        for lead in (0, 4, -100, -1):
            row = self._plan([5.0, 10.0], [5.0, 10.0], lead_ms=lead)
            self.assertEqual(row["moves"], [], lead)
            self.assertEqual(row["plan"], [], lead)
            self.assertEqual(row["action"], "skip: lead disabled", lead)

    def test_negative_lead_ms_is_an_argument_error(self):
        import apply_start_lead

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                apply_start_lead.main(["--reports-dir", folder, "--lead-ms", "-50"])
        self.assertEqual(caught.exception.code, 2)

    def test_equal_adjacent_tags_that_desync_skip_the_song(self):
        row = self._plan([10.0, 12.0, 15.0], [10.0, 10.0, 15.0])
        self.assertEqual(row["moves"], [])
        self.assertEqual(row["plan"], [])
        self.assertEqual(row["action"], "skip: LRC lines do not map to report entries")

    def test_extra_trailing_lines_skip_the_song(self):
        row = self._plan([5.0, 10.0], [5.0, 10.0, 20.0])
        self.assertEqual(row["action"], "skip: LRC lines do not map to report entries")


if __name__ == "__main__":
    unittest.main()
