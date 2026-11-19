"""CHOIR1: emitted times never go back in lyric order."""
import unittest

from multimodel_consensus import choose_consensus_overrides, enforce_lyric_order

# Choir 'S' Choir: entry 31 (index 30) is moved by consensus from 166.3 to 174.59
# while chant rows 32-34 stay at their CTC times 167.97 / 171.33 / 173.35.
WRITTEN = [160.0, 165.19, 166.33, 167.97, 171.33, 173.35, 196.68]
STATUSES = ["provisional_unresolved"] * 7
MODELS = {
    2: {"mms": 174.586, "mms1b:eng:roman": 174.586, "mms1b:jpn:native": 174.246,
        "ja-ctc:x:native": 174.586, "en-ctc:a:roman": 207.0},
    3: {"mms": 178.447, "mms1b:eng:roman": 204.5, "en-ctc:a:roman": 208.4},
}


class ConsensusLeavesSuccessorsBehind(unittest.TestCase):
    def test_override_then_order_stage_leaves_monotone_times(self):
        # The strict consensus path is unchanged and still accepts the override;
        # the order stage after it must leave the merged times in lyric order.
        overrides = choose_consensus_overrides(WRITTEN, STATUSES, MODELS)
        self.assertIn(2, overrides)
        times = list(WRITTEN)
        times[2] = overrides[2].seconds
        fixed = enforce_lyric_order(times, [True] * 7, MODELS)
        merged = list(times)
        for index, item in fixed.items():
            merged[index] = item.seconds
        self.assertEqual(merged, sorted(merged))

    def test_order_stage_replaces_followers_between_neighbours(self):
        times = list(WRITTEN)
        times[2] = 174.59
        movable = [True] * 7
        fixed = enforce_lyric_order(times, movable, MODELS)
        self.assertEqual(sorted(fixed), [3, 4, 5])
        merged = list(times)
        for index, item in fixed.items():
            merged[index] = item.seconds
            self.assertFalse(item.forced)
        self.assertEqual(merged, sorted(merged))
        self.assertTrue(all(174.59 < merged[i] < 196.68 for i in (3, 4, 5)))
        self.assertNotIn(2, fixed)

    def test_ordered_input_is_untouched(self):
        times = [1.0, 2.0, 2.0, 5.0]
        self.assertEqual(enforce_lyric_order(times, [True] * 4), {})

    def test_pinned_violator_is_forced_not_silently_clamped(self):
        times = [10.0, 20.0, 15.0, 30.0]
        fixed = enforce_lyric_order(times, [True, True, False, True])
        self.assertTrue(fixed[2].forced)
        self.assertGreaterEqual(fixed[2].seconds, 20.0)

    def test_tail_run_without_upper_neighbour(self):
        times = [10.0, 20.0, 30.0, 12.0, 13.0]
        fixed = enforce_lyric_order(times, [True] * 5)
        merged = list(times)
        for index, item in fixed.items():
            merged[index] = item.seconds
        self.assertEqual(merged, sorted(merged))

    def test_no_room_forces_and_reports(self):
        times = [10.0, 20.0, 10.5, 10.6, 20.02]
        fixed = enforce_lyric_order(times, [True] * 5)
        self.assertTrue(all(item.forced for item in fixed.values()))
        merged = list(times)
        for index, item in fixed.items():
            merged[index] = item.seconds
        self.assertEqual(merged, sorted(merged))


if __name__ == "__main__":
    unittest.main()
