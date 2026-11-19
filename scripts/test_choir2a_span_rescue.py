"""CHOIR2A: a coherent span cloud replaces outlier CTC rows; nothing else moves."""
import unittest

from multimodel_consensus import (
    build_span_windows,
    choose_consensus_overrides,
    choose_span_replacements,
    suspect_rows,
)

P = "provisional_unresolved"
S = "selected_valid"
FAMILIES = ("mms", "mms1b:eng:roman", "ja-ctc:x:native", "en-ctc:a:roman")


def cloud(*per_model):
    """Span output for one window: {model: [line0, line1, ...]}."""
    return dict(zip(FAMILIES, per_model))


class SuspectRows(unittest.TestCase):
    def test_outlier_versus_model_median(self):
        written = [10.0, 20.0, 30.0]
        statuses = [S, P, S]
        outputs = {1: {"a": 30.0, "b": 31.0, "c": 29.0, "d": 30.5}}
        self.assertEqual(suspect_rows(written, statuses, outputs), {1: "cloud-outlier"})

    def test_agreeing_ctc_is_not_suspect(self):
        written = [10.0, 20.0, 30.0]
        outputs = {1: {"a": 20.5, "b": 19.5, "c": 21.0, "d": 20.0}}
        self.assertEqual(suspect_rows(written, [S, P, S], outputs), {})

    def test_too_few_models_is_not_suspect(self):
        outputs = {1: {"a": 30.0, "b": 31.0}}
        self.assertEqual(suspect_rows([10.0, 20.0, 30.0], [S, P, S], outputs), {})

    def test_compressed_run_is_suspect(self):
        # Choir lines 40-42: three provisional rows one second apart.
        written = [234.8, 237.9, 238.9, 239.8, 262.5]
        statuses = [S, P, P, P, P]
        got = suspect_rows(written, statuses, {})
        self.assertEqual(got, {1: "compressed-run", 2: "compressed-run", 3: "compressed-run"})

    def test_two_close_rows_are_not_a_run(self):
        self.assertEqual(suspect_rows([1.0, 2.0, 5.5, 9.0], [P, P, P, S], {}), {})


class SpanWindows(unittest.TestCase):
    def test_window_covers_both_anchors_and_all_lines(self):
        written = [8.0, 20.0, 25.0, 40.0]
        statuses = [S, P, P, S]
        texts = ["a", "b", "c", "d"]
        windows = build_span_windows(written, statuses, texts, {1: "cloud-outlier"}, duration=100.0)
        self.assertEqual(len(windows), 1)
        w = windows[0]
        self.assertTrue(w["span"])
        self.assertEqual(w["texts"], ["a", "b", "c", "d"])
        self.assertEqual(w["line_indices"], [0, 1, 2, 3])
        self.assertEqual(w["run"], [1, 2])
        self.assertAlmostEqual(w["start"], 7.7)
        self.assertAlmostEqual(w["end"], 44.0)  # next anchor + tail

    def test_window_without_suspect_is_skipped(self):
        windows = build_span_windows([1.0, 5.0, 9.0], [S, P, S], ["a", "b", "c"], {})
        self.assertEqual(windows, ())

    def test_last_run_extends_to_audio_end(self):
        windows = build_span_windows([1.0, 5.0, 9.0], [S, P, P], ["a", "b", "c"], {2: "x"}, duration=60.0)
        self.assertEqual(windows[0]["end"], 60.0)
        self.assertEqual(windows[0]["line_indices"], [0, 1, 2])


class SpanReplacements(unittest.TestCase):
    WRITTEN = [8.0, 20.0, 25.0, 40.0]
    STATUSES = [S, P, P, S]

    def window(self):
        return build_span_windows(
            self.WRITTEN, self.STATUSES, ["a", "b", "c", "d"], {1: "x", 2: "x"}, 100.0
        )

    def test_coherent_cloud_replaces_outlier_ctc(self):
        out = {1: cloud([8.0, 12.0, 25.1, 40.0], [8.1, 12.2, 25.0, 40.1],
                        [7.9, 11.9, 25.3, 40.0], [8.0, 30.0, 25.1, 40.0])}
        got = choose_span_replacements(self.WRITTEN, self.STATUSES, self.window(), out, {1: "x", 2: "x"})
        self.assertEqual(sorted(got), [1])  # row 2: CTC 25.0 agrees with 25.1, untouched
        self.assertAlmostEqual(got[1].seconds, 12.1, delta=0.2)
        self.assertEqual(got[1].old_seconds, 20.0)
        self.assertGreaterEqual(len(got[1].support_families), 3)

    def test_two_families_are_not_enough(self):
        out = {1: cloud([8.0, 12.0, 25.0, 40.0], [8.0, 12.1, 25.0, 40.0],
                        [8.0, 30.0, 25.0, 40.0], [8.0, 18.0, 25.0, 40.0])}
        got = choose_span_replacements(self.WRITTEN, self.STATUSES, self.window(), out, {1: "x"})
        self.assertEqual(got, {})

    def test_disagreeing_cloud_changes_nothing(self):
        out = {1: cloud([8.0, 12.0, 25.0, 40.0], [8.0, 14.0, 25.0, 40.0],
                        [8.0, 16.0, 25.0, 40.0], [8.0, 18.0, 25.0, 40.0])}
        self.assertEqual(
            choose_span_replacements(self.WRITTEN, self.STATUSES, self.window(), out, {1: "x"}), {}
        )

    def test_cloud_outside_the_anchors_is_rejected(self):
        out = {1: cloud([8.0, 45.0, 25.0, 40.0], [8.0, 45.1, 25.0, 40.0],
                        [8.0, 44.9, 25.0, 40.0], [8.0, 45.0, 25.0, 40.0])}
        self.assertEqual(
            choose_span_replacements(self.WRITTEN, self.STATUSES, self.window(), out, {1: "x"}), {}
        )

    def test_non_suspect_row_never_moves(self):
        out = {1: cloud([8.0, 12.0, 30.0, 40.0], [8.0, 12.1, 30.1, 40.0],
                        [8.0, 12.2, 29.9, 40.0], [8.0, 12.0, 30.0, 40.0])}
        got = choose_span_replacements(self.WRITTEN, self.STATUSES, self.window(), out, {1: "x"})
        self.assertEqual(sorted(got), [1])

    def test_compressed_run_then_cloud(self):
        # Choir G-A shape: CTC squeezes three rows into 2 s, the cloud spreads them.
        written = [234.8, 237.9, 238.9, 239.8, 262.5]
        statuses = [S, P, P, P, P]
        far = {4: {m: 251.0 for m in FAMILIES}}  # CTC 262.5 is an outlier versus the cloud
        suspects = suspect_rows(written, statuses, far)
        windows = build_span_windows(written, statuses, list("abcde"), suspects, 280.0)
        line = lambda *t: list(t)
        out = {1: {
            "mms": line(234.8, 241.4, 244.8, 248.1, 251.0),
            "mms1b:eng:roman": line(234.8, 241.6, 244.7, 248.0, 250.8),
            "ja-ctc:x:native": line(234.8, 241.5, 244.9, 247.9, 251.1),
            "en-ctc:a:roman": line(234.8, 41.0, 244.8, 248.2, 250.9),
        }}
        got = choose_span_replacements(written, statuses, windows, out, suspects)
        self.assertEqual(sorted(got), [1, 2, 3, 4])
        self.assertAlmostEqual(got[1].seconds, 241.5, delta=0.2)
        self.assertAlmostEqual(got[4].seconds, 250.95, delta=0.2)
        times = [written[0]] + [got[k].seconds for k in (1, 2, 3, 4)]
        self.assertEqual(times, sorted(times))


class SpanGuards(unittest.TestCase):
    WRITTEN = [8.0, 20.0, 25.0, 40.0]
    STATUSES = [S, P, P, S]

    def run_rows(self, out, suspects=None):
        windows = build_span_windows(self.WRITTEN, self.STATUSES, list("abcd"), {1: "x", 2: "x"}, 100.0)
        return choose_span_replacements(
            self.WRITTEN, self.STATUSES, windows, out, suspects or {1: "x"}
        )

    def test_three_models_from_two_families_is_enough(self):
        out = {1: {
            "en-ctc:a:roman": [8.0, 12.0, 25.0, 40.0],
            "en-ctc:b:roman": [8.0, 12.2, 25.0, 40.0],
            "ja-ctc:x:native": [8.0, 12.1, 25.0, 40.0],
            "mms": [8.0, 30.0, 25.0, 40.0],
        }}
        self.assertEqual(sorted(self.run_rows(out)), [1])

    def test_one_family_is_never_enough(self):
        out = {1: {
            "en-ctc:a:roman": [8.0, 12.0, 25.0, 40.0],
            "en-ctc:b:roman": [8.0, 12.2, 25.0, 40.0],
            "en-ctc:c:roman": [8.0, 12.1, 25.0, 40.0],
            "mms": [8.0, 30.0, 25.0, 40.0],
        }}
        self.assertEqual(self.run_rows(out), {})

    def test_collapsed_lines_do_not_vote(self):
        # Choir line 3: three models put line 2 on the same onset as line 3.
        written = [8.0, 20.0, 25.0, 38.2, 60.0]
        statuses = [S, P, P, P, S]
        windows = build_span_windows(written, statuses, list("abcde"), {2: "x"}, 100.0)
        same = [8.0, 15.0, 37.9, 37.9, 60.0]
        out = {1: {"mms": same, "mms1b:eng:roman": same, "en-ctc:a:roman": same, "ja-ctc:x:native": same}}
        self.assertEqual(choose_span_replacements(written, statuses, windows, out, {2: "x"}), {})

    def test_landing_on_another_row_is_rejected(self):
        written = [8.0, 20.0, 12.1, 40.0]
        statuses = [S, P, P, S]
        windows = build_span_windows(written, statuses, list("abcd"), {1: "x"}, 100.0)
        out = {1: {m: [8.0, 12.0, 20.0, 40.0] for m in ("mms", "mms1b:eng:roman", "ja-ctc:x:native")}}
        self.assertEqual(choose_span_replacements(written, statuses, windows, out, {1: "x"}), {})

    def test_far_row_collision_does_not_block(self):
        # Only the neighbouring rows count: a stale CTC time two lines away
        # (Choir line 30 vs the chant line left at 167.97) must not veto.
        written = [8.0, 20.0, 50.0, 12.1, 90.0]
        statuses = [S, P, P, P, S]
        windows = build_span_windows(written, statuses, list("abcde"), {1: "x"}, 100.0)
        models = ("mms", "mms1b:eng:roman", "ja-ctc:x:native")
        out = {1: {m: [8.0, 12.0, 50.0, 80.0, 90.0] for m in models}}
        self.assertEqual(sorted(choose_span_replacements(written, statuses, windows, out, {1: "x"})), [1])

    def test_previous_line_must_fit_before_the_new_start(self):
        # A 30-letter line cannot end 1 s after it starts.
        written = [10.0, 20.0, 40.0]
        statuses = [S, P, S]
        texts = ["a" * 30, "b", "c"]
        windows = build_span_windows(written, statuses, texts, {1: "x"}, 100.0)
        models = ("mms", "mms1b:eng:roman", "ja-ctc:x:native")
        out = {1: {m: [10.0, 11.0, 40.0] for m in models}}
        self.assertEqual(choose_span_replacements(written, statuses, windows, out, {1: "x"}), {})
        out = {1: {m: [10.0, 14.0, 40.0] for m in models}}
        self.assertEqual(sorted(choose_span_replacements(written, statuses, windows, out, {1: "x"})), [1])


class StrictPathUnchanged(unittest.TestCase):
    def test_strict_consensus_ignores_span_machinery(self):
        # Same input as before CHOIR2A: only the strict gates decide.
        written = [10.0, 20.0, 30.0]
        statuses = [S, P, S]
        outputs = {1: {"mms": 20.1, "mms1b:eng:roman": 20.0, "ja-ctc:x:native": 19.9}}
        self.assertEqual(choose_consensus_overrides(written, statuses, outputs), {})


if __name__ == "__main__":
    unittest.main()
