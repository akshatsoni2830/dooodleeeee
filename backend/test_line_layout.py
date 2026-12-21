import unittest

from PIL import Image, ImageDraw

from backend.line_layout import clean_single_column_boxes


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
        boxes = clean_single_column_boxes(self.draw_lines())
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

    def test_two_column_page_falls_back_instead_of_merging_columns(self):
        self.assertIsNone(clean_single_column_boxes(self.draw_lines(columns=True)))

    def test_mixed_page_falls_back(self):
        self.assertIsNone(clean_single_column_boxes(self.draw_lines(mixed=True)))

    def test_blank_and_ruled_pages_fall_back(self):
        self.assertIsNone(clean_single_column_boxes(Image.new("L", (1000, 480), 255)))
        image = self.draw_lines()
        ImageDraw.Draw(image).line((10, 70, 950, 70), fill=20, width=3)
        self.assertIsNone(clean_single_column_boxes(image))


if __name__ == "__main__":
    unittest.main()
