"""CHOIR2C: split-cloud guard, vocal onset candidates, window end at the stem's last sound."""
import unittest

from multimodel_consensus import (
    build_span_windows,
    choose_span_replacements,
    enforce_lyric_order,
    vocal_silences,
    vocal_active_end,
    vocal_onsets,
)

P = "provisional_unresolved"
T = "selected_valid"
MMS = "mms"
M1E = "mms1b:eng:roman"
M1J = "mms1b:jpn:native"
JA = "ja-ctc:x:native"
FB = "en-ctc:a:roman"
JG = "en-ctc:b:roman"
TA = "en-ctc:c:roman"
LONG = "abcdefghij"  # 10 letters -> 0.8 s fit


def run_case(written, statuses, per_model, *, onsets=(), suspects=None):
    """One window over every row; per_model maps model -> list of line times."""
    n = len(written)
    texts = [LONG] * n
    suspects = suspects if suspects is not None else {
        i: "cloud-outlier" for i in range(n) if statuses[i] == P
    }
    windows = build_span_windows(written, statuses, texts, suspects)
    key = windows[0]["entry_index"]
    return choose_span_replacements(
        written, statuses, windows, {key: per_model}, suspects, onsets=onsets
    )


def envelope(spec, hop=0.05):
    """spec: [(seconds, dB), ...] -> list of dB per hop."""
    out = []
    for seconds, level in spec:
        out.extend([level] * int(round(seconds / hop)))
    return out


class VocalOnsets(unittest.TestCase):
    def test_gap_after_silence_of_eight_tenths(self):
        env = envelope([(2.0, -20), (0.8, -60), (2.0, -20)])
        self.assertIn((2.8, "gap"), vocal_onsets(env))

    def test_short_silence_is_a_dip_not_a_gap(self):
        env = envelope([(2.0, -20), (0.3, -60), (2.0, -20)])
        kinds = [
            tier for time, tier in vocal_onsets(env)
            if abs(time - 2.3) < 0.01 and tier != "step"
        ]
        self.assertEqual(kinds, ["dip"])

    def test_level_step_is_a_step(self):
        env = envelope([(3.0, -12), (3.0, -26)])
        self.assertTrue(any(
            tier == "step" and abs(time - 3.0) < 0.1 for time, tier in vocal_onsets(env)
        ))

    def test_continuous_singing_has_no_onset(self):
        self.assertEqual(vocal_onsets(envelope([(6.0, -20)])), ())

    def test_silence_at_the_end_is_not_a_reentry(self):
        self.assertEqual(
            [item for item in vocal_onsets(envelope([(3.0, -20), (2.0, -60)])) if item[1] != "step"],
            [],
        )

    def test_active_end_is_the_last_sound(self):
        env = envelope([(3.0, -20), (2.0, -60)])
        self.assertAlmostEqual(vocal_active_end(env), 3.0, places=2)
        self.assertIsNone(vocal_active_end(envelope([(1.0, -80)])))


class WindowEnd(unittest.TestCase):
    def test_last_run_ends_at_stem_silence_plus_margin_when_sooner(self):
        written = [10.0, 11.0, 12.0]
        statuses = [T, P, P]
        texts = ["a", "b", "c"]
        windows = build_span_windows(written, statuses, texts, {1: "x"}, active_end=30.0)
        self.assertAlmostEqual(windows[0]["end"], 31.0, places=3)

    def test_stem_end_later_than_the_cap_does_not_extend_the_window(self):
        windows = build_span_windows(
            [10.0, 11.0, 12.0], [T, P, P], ["a", "b", "c"], {1: "x"}, active_end=99.0
        )
        self.assertAlmostEqual(windows[0]["end"], windows[0]["start"] + 30.0, places=3)

    def test_without_measurement_the_old_cap_stays(self):
        windows = build_span_windows([10.0, 11.0, 12.0], [T, P, P], ["a", "b", "c"], {1: "x"})
        self.assertAlmostEqual(windows[0]["end"], windows[0]["start"] + 30.0, places=3)

    def test_trusted_row_after_still_decides_the_end(self):
        windows = build_span_windows(
            [10.0, 11.0, 30.0], [T, P, T], ["a", "b", "c"], {1: "x"}, active_end=99.0
        )
        self.assertAlmostEqual(windows[0]["end"], 34.0, places=3)


class CloudChoice(unittest.TestCase):
    """Rows: trusted at 10 s, suspect row k=1 (CTC time 25), trusted at 60 s."""

    written = [10.0, 25.0, 60.0]
    statuses = [T, P, T]

    def one(self, times, **kw):
        # per_model: every model reports [10.0, t, 60.0]
        per_model = {name: [10.0, t, 60.0] for name, t in times.items()}
        return run_case(self.written, self.statuses, per_model, **kw)

    def test_larger_cloud_beats_cluster_that_agrees_with_ctc(self):
        # FB/JG/TA/M1J at 24.2 (4 models), MMS/M1E at 25.2 (beside the written time, outside the 0.10 s support tolerance).
        got = self.one({FB: 24.2, JG: 24.2, TA: 24.25, M1J: 24.3, MMS: 25.2, M1E: 25.22, JA: 40.0})
        self.assertAlmostEqual(got[1].seconds, 24.24, delta=0.1)

    def test_split_cloud_with_ctc_side_needs_a_clear_lead(self):
        # 3 models at 31.0 against 2 at the CTC time: lead 1 is not enough.
        got = self.one({JG: 31.0, MMS: 31.05, M1E: 31.1, FB: 25.0, M1J: 25.1, TA: 45.0, JA: 50.0})
        self.assertEqual(got, {})

    def test_split_cloud_is_decided_by_the_onset_even_for_one_model(self):
        got = self.one(
            {JG: 31.0, MMS: 31.05, M1E: 31.1, FB: 25.2, M1J: 25.3, TA: 40.2, JA: 50.0},
            onsets=((40.4, "dip"),),
        )
        self.assertAlmostEqual(got[1].seconds, 40.4, places=2)
        self.assertIn("onset", got[1].reason)

    def test_non_ctc_split_without_onset_keeps_the_larger_side(self):
        got = self.one({FB: 40.0, TA: 40.1, JA: 40.2, M1E: 45.0, M1J: 45.1, MMS: 50.0, JG: 52.0})
        self.assertAlmostEqual(got[1].seconds, 40.1, delta=0.2)

    def test_non_ctc_split_goes_to_the_side_at_an_onset(self):
        got = self.one(
            {FB: 40.0, TA: 40.1, M1E: 40.2, JG: 45.0, JA: 45.1, MMS: 50.0, M1J: 52.0},
            onsets=((45.05, "step"),),
        )
        self.assertAlmostEqual(got[1].seconds, 45.05, delta=0.1)

    def test_single_model_never_wins_a_row_without_a_split(self):
        got = self.one(
            {JG: 40.0, MMS: 45.0, M1E: 50.0, FB: 52.0, M1J: 53.0, TA: 54.0, JA: 56.0},
            onsets=((40.1, "dip"),),
        )
        self.assertEqual(got, {})

    def test_cloud_must_fit_before_a_backed_next_row(self):
        # Row 1 -> 2 are both suspects; row 2's CTC time (34) is backed by two
        # span models, so row 1 may not be placed after it.
        written = [10.0, 25.0, 34.0, 60.0]
        statuses = [T, P, P, T]
        per_model = {
            FB: [10.0, 38.0, 34.0, 60.0], JG: [10.0, 38.1, 34.1, 60.0],
            TA: [10.0, 38.2, 50.0, 60.0], MMS: [10.0, 38.0, 55.0, 60.0],
        }
        self.assertNotIn(1, run_case(written, statuses, per_model))


class PairChain(unittest.TestCase):
    def test_two_models_only_continue_a_chain(self):
        written = [10.0, 20.0, 21.0, 60.0]
        statuses = [T, P, P, T]
        # Row 1: three models at 30 (placed). Row 2: only a pair at 45.
        per_model = {
            FB: [10.0, 30.0, 45.0, 60.0], JG: [10.0, 30.1, 50.0, 60.0],
            JA: [10.0, 30.2, 55.0, 60.0], M1J: [10.0, 20.0, 45.1, 60.0],
        }
        got = run_case(written, statuses, per_model)
        self.assertIn(1, got)
        self.assertIn(2, got)
        # Same pair, but the row before it was not placed: stays.
        per_model[FB][1], per_model[JG][1], per_model[JA][1] = 20.0, 20.1, 20.2
        per_model[M1J][1] = 20.3
        got = run_case(written, statuses, per_model)
        self.assertNotIn(2, got)


class OnsetOnly(unittest.TestCase):
    def test_first_row_after_a_trusted_row_takes_the_gap_onset(self):
        written = [2.2, 20.0, 25.0, 60.0]
        statuses = [T, P, P, T]
        scatter = {
            FB: [2.2, 15.3, 30.0, 60.0], JG: [2.2, 32.0, 36.0, 60.0],
            TA: [2.2, 10.2, 41.0, 60.0], JA: [2.2, 5.4, 48.0, 60.0],
        }
        got = run_case(written, statuses, scatter, onsets=((8.4, "gap"), (9.3, "dip")))
        self.assertAlmostEqual(got[1].seconds, 8.4, places=2)
        self.assertIn("onset-only", got[1].reason)

    def test_later_rows_are_not_placed_by_onset_alone(self):
        written = [2.2, 20.0, 25.0, 60.0]
        statuses = [T, P, P, T]
        scatter = {
            FB: [2.2, 15.3, 30.0, 60.0], JG: [2.2, 32.0, 36.0, 60.0],
            TA: [2.2, 10.2, 41.0, 60.0], JA: [2.2, 5.4, 48.0, 60.0],
        }
        got = run_case(written, statuses, scatter, onsets=((8.4, "gap"), (42.0, "gap")))
        self.assertNotIn(2, got)

    def test_needs_a_model_within_reach_of_the_onset(self):
        written = [2.2, 20.0, 60.0]
        statuses = [T, P, T]
        scatter = {FB: [2.2, 40.0, 60.0], JG: [2.2, 47.0, 60.0], TA: [2.2, 52.0, 60.0]}
        got = run_case(written, statuses, scatter, onsets=((8.4, "gap"),))
        self.assertEqual(got, {})


class WeightedOrderSpread(unittest.TestCase):
    times = [10.0, 30.0, 5.0, 6.0, 50.0]
    movable = [False, False, True, True, False]

    def test_even_spread_is_the_default(self):
        fixed = enforce_lyric_order(self.times, self.movable)
        self.assertAlmostEqual(fixed[2].seconds, 30.0 + 20.0 / 3, places=3)
        self.assertAlmostEqual(fixed[3].seconds, 30.0 + 40.0 / 3, places=3)

    def test_text_length_shares_the_gap(self):
        # intervals: row 1 (10 letters) -> 2 (10) -> 3 (40) -> row 4
        fixed = enforce_lyric_order(
            self.times, self.movable, None, weights=[10, 10, 10, 40, 10]
        )
        self.assertAlmostEqual(fixed[2].seconds, 30.0 + 20.0 * 10 / 60, places=3)
        self.assertAlmostEqual(fixed[3].seconds, 30.0 + 20.0 * 20 / 60, places=3)

    def test_spread_ends_where_the_silence_before_the_next_row_starts(self):
        # next row at 50 s follows a silence 44-50 s: the lines are sung by 44 s
        fixed = enforce_lyric_order(
            self.times, self.movable, None, weights=[10, 10, 10, 40, 10],
            silences=[(44.0, 49.9)],
        )
        self.assertAlmostEqual(fixed[2].seconds, 30.0 + 14.0 * 10 / 60, places=3)
        self.assertAlmostEqual(fixed[3].seconds, 30.0 + 14.0 * 20 / 60, places=3)

    def test_silence_elsewhere_is_ignored(self):
        fixed = enforce_lyric_order(
            self.times, self.movable, None, weights=[10, 10, 10, 40, 10],
            silences=[(36.0, 40.0)],
        )
        self.assertAlmostEqual(fixed[2].seconds, 30.0 + 20.0 * 10 / 60, places=3)


class VocalSilences(unittest.TestCase):
    def test_silence_start_and_end(self):
        env = envelope([(2.0, -20), (1.0, -60), (2.0, -20), (0.3, -60), (1.0, -20)])
        self.assertEqual(vocal_silences(env), ((2.0, 3.0),))


if __name__ == "__main__":
    unittest.main()
