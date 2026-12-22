import unittest
from contextlib import nullcontext
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

from backend.line_layout import straighten
from backend.piece_layout import around, column_gap, covers, ink_lines, lines_on, rows, with_missed
from backend.punctuation import close_punctuation


def line_boxes(page, found=()):
    return [around(line) for line in lines_on(page, list(found))]


class CleanLayoutTests(unittest.TestCase):
    @staticmethod
    def draw_lines(*, columns=False, mixed=False):
        image = Image.new("L", (1000, 480), 255)
        draw = ImageDraw.Draw(image)
        for index, y in enumerate((40, 120, 200, 280, 360)):
            # Draw synthetic, deliberately disconnected glyph-like strokes with
            # variable heights, indent, and line length; don't use a real corpus.
            anchors = [(44 + index, 29 - index)]
            if columns:
                anchors = [(44 + index, 12), (600 + index, 12)]
            for x, count in anchors:
                for j in range(count):
                    u = x + j * 25 + (j // 6) * 14
                    if u + 14 >= image.width:
                        break
                    delta = (j % 4) - 1
                    draw.line([(u, y + 26), (u + 3, y + 6 + delta),
                               (u + 11, y + 5 + delta), (u + 13, y + 26)],
                              fill=30, width=4)
                    draw.line([(u + 1, y + 16), (u + 9, y + 19)],
                              fill=25, width=4)
        if mixed:
            draw.rectangle((670, 15, 900, 425), outline=20, width=5)
            draw.line((678, 425, 898, 15), fill=20, width=8)
        return image

    def test_clean_page_groups_words_and_keeps_five_lines_in_order(self):
        boxes = line_boxes(self.draw_lines())
        self.assertIsNotNone(boxes)
        self.assertEqual(len(boxes), 5)
        for i, (left, top, right, bottom) in enumerate(boxes):
            expected = 40 + i * 80
            self.assertLessEqual(top, expected + 6)
            self.assertGreaterEqual(bottom, expected + 27)
            self.assertLessEqual(left, 46 + i)
            self.assertGreater(right, 690 - i * 25)
            if i:
                self.assertGreater(top, boxes[i - 1][3])

    def test_two_columns_are_read_one_after_the_other(self):
        boxes = line_boxes(self.draw_lines(columns=True))
        self.assertEqual(len(boxes), 10)
        self.assertTrue(all(box[2] < 500 for box in boxes[:5]) and all(box[0] > 500 for box in boxes[5:]))
        self.assertEqual([box[1] // 80 for box in boxes], [0, 1, 2, 3, 4] * 2)

    def test_a_heading_above_two_columns_comes_first(self):
        page = Image.new("L", (1000, 580), 255)
        page.paste(self.draw_lines().crop((0, 0, 700, 80)), (150, 0))
        page.paste(self.draw_lines(columns=True), (0, 100))
        boxes = line_boxes(page)
        self.assertEqual(len(boxes), 11)
        self.assertTrue(boxes[0][0] < 300 and boxes[0][2] > 700, "the heading is one line")
        self.assertTrue(all(box[2] < 500 for box in boxes[1:6]) and all(box[0] > 500 for box in boxes[6:]))

    def test_numbers_far_to_the_right_stay_on_their_own_line(self):
        for drop in (0, 12):  # the right end of a page often lies a little lower or higher
            page = self.draw_lines()
            ImageDraw.Draw(page).rectangle((250, 0, 999, 479), fill=255)
            page.paste(self.draw_lines().crop((44, 0, 100, 440)), (900, drop))
            lines = lines_on(self.ruled(page), [])
            self.assertEqual([len(line) for line in lines], [2] * 5)
            for i, (words, number) in enumerate(lines):
                self.assertTrue(words[2] < 270 and number[0] > 880)
                self.assertAlmostEqual(number[1], 40 + 80 * i + drop, delta=8)

    def test_mixed_page_falls_back(self):
        self.assertIsNone(ink_lines(self.draw_lines(mixed=True)))

    def test_blank_page_falls_back(self):
        self.assertIsNone(ink_lines(Image.new("L", (1000, 480), 255)))

    def ruled(self, image):
        draw = ImageDraw.Draw(image)
        for y in range(70, 480, 80):
            draw.line((0, y, 999, y), fill=120, width=3)
        draw.line((25, 0, 25, 479), fill=120, width=3)
        return image

    def test_ruled_paper_and_margins_are_not_taken_for_writing(self):
        plain, ruled = line_boxes(self.draw_lines()), line_boxes(self.ruled(self.draw_lines()))
        self.assertEqual(len(ruled), 5)
        for (left, _, right, _), (left_ruled, _, right_ruled, _) in zip(plain, ruled):
            self.assertAlmostEqual(left, left_ruled, delta=8)  # a margin inside the box would be read as "I"
            self.assertAlmostEqual(right, right_ruled, delta=8)

    def test_folds_are_not_taken_for_writing(self):
        page = self.draw_lines()
        draw = ImageDraw.Draw(page)
        draw.line((0, 178, 999, 186), fill=70, width=5)
        draw.line((520, 0, 512, 479), fill=70, width=5)
        self.assertEqual(len(line_boxes(page)), 5)

    def test_a_short_word_apart_from_the_rest_is_kept_even_if_the_detector_missed_it(self):
        page = Image.new("L", (1000, 480), 255)
        page.paste(self.draw_lines(), (180, 0))
        ImageDraw.Draw(page).ellipse((60, 217, 72, 223), fill=30)  # an "a", without tall letters
        line = lines_on(page, [(224, 40 + 80 * i, 960, 67 + 80 * i) for i in range(5)])[2]
        self.assertLess(line[0][0], 62)

    def test_a_long_low_word_is_not_taken_for_a_ruled_line(self):
        page = self.draw_lines()
        draw = ImageDraw.Draw(page)
        draw.rectangle((40, 195, 330, 235), fill=255)
        low = [(50 + 9 * i, 224 - 16 * (i % 2)) for i in range(23)]  # joined up, like "women"
        draw.line(low, fill=30, width=4)
        self.assertLess(lines_on(page, [(340, 200, 780, 227)])[2][0][0], 52)

    def test_shadows_do_not_hide_lines(self):
        page = self.draw_lines()
        shadow = Image.linear_gradient("L").rotate(90).resize(page.size).point(lambda value: 150 + value * 105 // 255)
        self.assertEqual(len(line_boxes(ImageChops.multiply(page, shadow))), 5)

    def test_descender_tails_are_not_extra_lines(self):
        image = self.draw_lines()
        draw = ImageDraw.Draw(image)
        for y in (120, 280):
            for x in (150, 160, 170, 400):
                draw.line((x, y + 32, x - 6, y + 58), fill=30, width=4)
        self.assertEqual(len(line_boxes(image)), 5)

    def test_short_lines_are_kept(self):
        image = self.draw_lines()
        ImageDraw.Draw(image).rectangle((130, 195, 999, 235), fill=255)  # leave only a few letters of line three
        self.assertEqual(len(line_boxes(image)), 5)

    def test_small_tilt_is_removed_and_level_pages_are_untouched(self):
        level = self.draw_lines()
        self.assertIs(straighten(level), level)
        blank = Image.new("L", (1000, 480), 255)
        self.assertIs(straighten(blank), blank)
        for angle in (-3, 2):
            tilted = level.rotate(angle, expand=True, fillcolor=255)
            fixed = straighten(tilted)
            self.assertIsNot(fixed, tilted)
            self.assertEqual(len(line_boxes(fixed)), 5)
            self.assertIs(straighten(fixed), fixed, "nothing should be left to correct")

    def test_lines_must_cover_what_the_other_detector_found(self):
        lines = [(0, 0, 500, 40), (0, 80, 500, 120)]
        self.assertTrue(covers(lines, []))
        self.assertTrue(covers(lines, [(10, 2, 200, 38), (210, 2, 480, 38), (10, 84, 480, 118)]))
        self.assertFalse(covers(lines, [(10, 2, 200, 38), (600, 0, 900, 40), (600, 80, 900, 120)]))

    def test_fragments_join_only_the_line_they_are_level_with(self):
        found = [(100, y, 300, y + 40) for y in (0, 80, 160, 240)]
        self.assertEqual([len(line) for line in rows(found + [(900, 10, 960, 40), (900, 165, 960, 200)])], [2, 1, 2, 1])
        between = (900, 40, 960, 80)
        self.assertIn([between], rows(found + [between]), "halfway between two lines it joins neither")
        self.assertEqual(rows([]), [])

    def test_only_columns_of_text_are_divided(self):
        self.assertEqual(column_gap([box for y in range(0, 400, 80) for box in ((0, y, 400, y + 40), (500, y, 900, y + 40))]), (400, 500, 0))
        self.assertIsNone(column_gap([box for y in range(0, 400, 80) for box in ((0, y, 200, y + 40), (800, y, 900, y + 40))]), "a list")
        self.assertIsNone(column_gap([(0, y, 900, y + 40) for y in range(0, 400, 80)]))
        self.assertIsNone(column_gap([]))

    def test_a_hole_in_what_the_detector_found_does_not_cut_through_words(self):
        page = self.draw_lines()
        holed = [box for y in (40, 120, 200, 280, 360) for box in ((44, y, 400, y + 27), (480, y, 780, y + 27))]
        self.assertIsNotNone(column_gap(holed))
        self.assertEqual([len(line) for line in lines_on(page, holed)], [1] * 5)
        self.assertEqual(len(lines_on(self.draw_lines(columns=True), [])), 10, "a real gap still divides the page")

    def test_a_mark_far_from_any_line_never_gives_an_upside_down_box(self):
        page = Image.new("L", (1000, 900), 255)
        page.paste(self.draw_lines(), (0, 0))
        ImageDraw.Draw(page).line((900, 700, 912, 726), fill=30, width=4)
        for line in ink_lines(page):
            for left, top, right, bottom in line:
                self.assertTrue(left < right and top < bottom)

    def test_unevenly_spaced_lines_that_the_detector_missed_are_still_read(self):
        page, tops = Image.new("L", (1000, 520), 255), (20, 130, 200, 310, 400)
        for top in tops:
            page.paste(self.draw_lines().crop((0, 40, 1000, 70)), (0, top))
        seen = [(44, top, 780, top + 27) for top in tops[1:]]
        for wrong in (None, 220):  # as measured, and as if measured badly the first time
            with patch("backend.piece_layout._line_pitch", return_value=wrong) if wrong else nullcontext():
                lines = lines_on(page, seen)
            self.assertEqual([round(line[0][1] / 10) for line in lines], [2, 13, 20, 31, 40])
        with patch("backend.piece_layout.covers", return_value=False):  # nothing but the detector's boxes to go by
            self.assertEqual(len(lines_on(page, seen)), 5)

    def test_text_that_only_the_detector_saw_is_put_back_once(self):
        lines = [[(0, 0, 400, 40)], [(0, 160, 400, 200)]]
        lost, beside = (0, 80, 380, 120), (800, 165, 880, 200)
        self.assertEqual(with_missed(lines, [(0, 2, 390, 38), lost, beside]), [lines[0], [lost], [*lines[1], beside]])
        self.assertEqual(with_missed([lines[0]], [(0, 300, 380, 340)]), [lines[0], [(0, 300, 380, 340)]])


class PunctuationTests(unittest.TestCase):
    def test_only_spaces_around_punctuation_are_removed(self):
        for read, expected in (
            ("Yes , I think so .", "Yes, I think so."), ("Why ? Because !", "Why? Because!"), ("wait . . .", "wait..."),
            ('" But , " he said .', '"But," he said.'), ('" But Ethel and me', '"But Ethel and me'), ('come home . "', 'come home."'),
            ("a sea - sized .5 of 3.14", "a sea - sized .5 of 3.14"), ("already, fine.", "already, fine."), ("", ""),
            ('<a href="x.html">Home</a>', '<a href="x.html">Home</a>'), ('<h1 class="big">Hi, you!</h1>', '<h1 class="big">Hi, you!</h1>'),
        ):
            with self.subTest(read=read):
                self.assertEqual(close_punctuation(read), expected)
                self.assertEqual(close_punctuation(read).replace(" ", ""), read.replace(" ", ""), "no character may be added or lost")


if __name__ == "__main__":
    unittest.main()
