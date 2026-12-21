import unittest

from backend.fragment_layout import merge_paddle_fragments


class FragmentLayoutTests(unittest.TestCase):
    def test_merges_neighboring_fragments_but_not_adjacent_rows(self):
        boxes = [(8, 10, 60, 30), (66, 12, 102, 31), (8, 35, 59, 55)]
        self.assertEqual(merge_paddle_fragments(boxes), [(8, 10, 102, 31), boxes[-1]])

    def test_preserves_even_narrow_repeated_column_gutter(self):
        boxes = [(8, 10, 60, 30), (66, 10, 110, 30),
                 (8, 45, 61, 65), (67, 45, 110, 65)]
        self.assertEqual(merge_paddle_fragments(boxes), boxes)

    def test_rejects_wide_gap_overlaps_and_vertical_drift(self):
        for boxes in (
            [(8, 10, 60, 30), (85, 10, 120, 30)],
            [(8, 10, 60, 30), (53, 10, 110, 30)],
            [(8, 10, 60, 30), (62, 16, 110, 36)],
            [(65, 10, 110, 30), (8, 10, 60, 30)],
        ):
            self.assertEqual(merge_paddle_fragments(boxes), boxes)

    def test_no_transitive_drift_across_a_chain(self):
        boxes = [(8, 10, 60, 30), (62, 14, 110, 34), (113, 18, 160, 38)]
        self.assertEqual(merge_paddle_fragments(boxes), [(8, 10, 110, 34), boxes[-1]])
