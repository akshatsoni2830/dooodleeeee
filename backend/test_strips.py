"""Made-up text and lost lines, with stand-ins for the OCR models. The stand-in reader always answers, like the real one."""
import os
import random
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from api_fixture import function_tests

sys.path.insert(0, str(Path(__file__).parents[1]))
with patch.dict(sys.modules, {"torch": sys.modules.get("torch", types.ModuleType("torch"))}):
    from backend import ocr
from backend.strips import like_writing, looping, parts, unmerge  # noqa: E402

RUNAWAY = "0" + " 000" * 95


def words(draw, x, y, count, shade=30):
    """Letter-like strokes in words of five. Returns where they end."""
    for i in range(count):
        left = x + i * 24 + i // 5 * 22
        draw.line((left, y + 24, left + 7, y + 6 * (i % 3), left + 14, y + 24), fill=shade, width=4)
    return left + 16


def sheet(size=(1600, 500)):
    page = Image.new("L", size, 235)
    return page, ImageDraw.Draw(page)


def clutter(page, box):
    """Dark, short, upright strokes all over a strip, as the grain of a table gives."""
    draw, pick = ImageDraw.Draw(page), random.Random(4)
    for _ in range((box[2] - box[0]) * (box[3] - box[1]) // 300):
        x, y = pick.randrange(box[0], box[2]), pick.randrange(box[1], box[3])
        draw.line((x, y, x, min(box[3], y + 30)), fill=60, width=5)


def transcribe(page, strips, found, read, closer=lambda alone: []):
    """Run the real transcribe on given strips. read(box) stands in for the model, found for the detector."""
    asked = []

    def read_crops(_, boxes):
        asked.extend(boxes)
        return [read(box) for box in boxes]

    with patch.object(ocr, "straighten", lambda image: image), patch.object(ocr, "clean_page", lambda image: image), patch.object(ocr, "detect_line_boxes", lambda _: strips), \
            patch.object(ocr, "find_text", lambda image: found if image.size == page.size else closer(image)), patch.object(ocr, "read_crops", read_crops):
        return ocr.transcribe(page), asked


def test_repeated_text_is_told_from_real_repeats():
    for text in (RUNAWAY, "way from many many many many many", "of the end of the end of the end of the end of", "Here are the plans ____________________"):
        assert looping(text), text
    for text in ("no no no, not that", "1 000 000 000", "10 10 10", "Contents ........ 4", "had had had", "very very good", "a a b b a a b b", ""):
        assert not looping(text), text


def test_a_strip_is_cut_only_at_very_wide_gaps_and_keeps_all_its_ink():
    page, draw = sheet()
    end = words(draw, 40, 100, 15)
    words(draw, 1400, 100, 5)
    ink = (np.asarray(page) < 128).astype(np.uint8)
    cut = parts(ink, (30, 90, 1590, 130))
    assert len(cut) == 2 and end <= cut[0][2] < cut[1][0] <= 1400
    assert sum(ink[t:b, l:r].sum() for l, t, r, b in cut) == ink.sum()
    assert parts(ink, (30, 90, end + 5, 130)) == [(30, 90, end + 5, 130)], "spaces between words are not gaps"
    assert parts(ink, (30, 300, 1590, 340)) == [(30, 300, 1590, 340)], "no ink"


def test_ink_of_a_table_top_or_a_ruled_line_is_not_like_writing():
    page, draw = sheet()
    words(draw, 40, 60, 40)
    clutter(page, (0, 200, 1600, 260))
    draw.line((0, 400, 1600, 404), fill=90, width=3)
    ink = (np.asarray(page) < 128).astype(np.uint8)
    assert like_writing(ink, (30, 50, 1300, 94))
    for strip in ((0, 200, 1600, 260), (0, 380, 1600, 420), (0, 300, 1600, 340)):
        assert not like_writing(ink, strip), strip


def test_only_lines_seen_one_above_the_other_are_cut_apart():
    strip = (0, 0, 1000, 200)
    assert unmerge(strip, [(20, 20, 900, 60), (30, 110, 880, 150)]) == [(0, 0, 1000, 85), (0, 85, 1000, 200)]
    for one in ([], [(20, 20, 400, 60)], [(20, 20, 400, 60), (450, 30, 900, 70)], [(20, 20, 400, 60), (700, 90, 760, 130)]):
        assert unmerge(strip, one) == [strip], one


def test_letters_of_the_next_line_that_peek_into_a_strip_do_not_cut_it():
    strip, line = (0, 0, 1300, 136), (0, 20, 1290, 90)
    for peeking in ([(960, 85, 1290, 136)], [(960, 95, 1290, 132)], [(200, 0, 330, 24)], [(200, 0, 330, 24), (960, 85, 1290, 136)]):
        assert unmerge(strip, [line, *peeking]) == [strip], peeking
    assert len(unmerge(strip, [(0, 5, 1290, 60), (0, 75, 1200, 136)])) == 2, "a whole line that touches the edge still counts"
    assert len(unmerge(strip, [(0, 5, 1290, 60), (0, 75, 300, 130)])) == 2, "a short last line still counts"
    assert len(unmerge(strip, [(0, 5, 1290, 60), (0, 80, 300, 136)])) == 2, "also when it touches the edge, as it is as tall as the other"


def test_nothing_is_read_from_a_strip_without_writing_and_one_empty_line_marks_it():
    page, draw = sheet()
    clutter(page, (0, 0, 1600, 200))
    words(draw, 40, 250, 40)
    strips = [(0, 0, 1600, 100), (0, 100, 1600, 200), (30, 240, 1300, 284), (0, 400, 1600, 460)]
    lines, asked = transcribe(page, strips, [(40, 250, 1280, 278)], lambda box: ("a real line" if box[1] == 240 else "HelpLearn to edit", True))
    assert lines == ["", "a real line", ""] and asked == [strips[2]]


def test_writing_that_the_detector_misses_is_still_read():
    page, draw = sheet()
    words(draw, 40, 100, 40)
    clutter(page, (0, 300, 1600, 360))
    strip, dark = (30, 90, 1300, 134), (0, 300, 1600, 360)
    lines, asked = transcribe(page, [strip], [], lambda box: ("kept", True))
    assert lines == ["kept"] and asked == [strip], "by the look of its ink"
    lines, asked = transcribe(page, [dark], [], lambda box: ("kept", True), closer=lambda alone: [(60, 70, 800, 90)])
    assert lines == ["kept"] and asked == [dark], "by a closer look"
    tall = lambda alone: [(60, 70, 800, 90)] if (np.ptp(np.asarray(alone), axis=1) > 20).sum() > 28 else []
    lines, asked = transcribe(page, [dark], [], lambda box: ("kept", True), closer=tall)
    assert lines == ["kept"] and asked == [dark], "by a closer look at a larger size"


def test_what_the_detector_sees_on_blank_paper_is_not_writing():
    page = sheet()[0]
    lines, asked = transcribe(page, [(0, 100, 1600, 160)], [], lambda box: ("1 000 000", True), closer=lambda alone: [(60, 70, 800, 90)])
    assert lines == [""] and not asked


def test_a_strip_that_runs_on_is_read_again_from_what_was_seen_in_it():
    page, draw = sheet()
    words(draw, 40, 100, 40)
    strip, seen = (30, 60, 1300, 134), [(40, 95, 300, 130), (330, 95, 1290, 130)]
    whole = {strip: (RUNAWAY, False)}
    lines, asked = transcribe(page, [strip], seen, lambda box: whole.get(box, ("the plans", True)))
    assert lines == ["the plans"] and asked == [strip, (40, 95, 1290, 130)]
    for runaway in ((RUNAWAY, False), (RUNAWAY, True), ("cut off in the middle of", False)):
        lines, asked = transcribe(page, [strip], seen, lambda box: runaway)
        assert lines == [""] and len(asked) == 2, "it is tried once more, then left for the user instead of being made up"


def test_words_beside_a_wide_gap_are_read_apart_and_stay_on_one_line():
    page, draw = sheet()
    end = words(draw, 40, 100, 10)
    words(draw, 1400, 100, 5)
    for left, right in ((("milk", True), ("2.50", True)), (("milk", True), (RUNAWAY, False))):
        lines, asked = transcribe(page, [(30, 90, 1590, 134)], [(40, 95, end, 128), (1400, 95, 1520, 128)], lambda box: left if box[0] < 700 else right)
        assert lines == (["milk 2.50"] if right[1] else ["milk", ""]), "what was read is kept beside the mark"


def test_no_line_is_lost_from_a_strip_that_holds_two():
    page, draw = sheet()
    words(draw, 40, 100, 40)
    words(draw, 40, 180, 40)
    lines, asked = transcribe(page, [(30, 80, 1300, 220)], [(40, 98, 1290, 126), (40, 178, 1290, 206)], lambda box: ("upper" if box[1] < 120 else "lower", True))
    assert lines == ["upper", "lower"] and asked == [(30, 80, 1300, 152), (30, 152, 1300, 220)]


def test_a_dense_page_is_read_strip_by_strip_in_order_as_before():
    page, draw = sheet((1600, 2200))
    strips = [(30, 40 + 50 * i, 1300, 84 + 50 * i) for i in range(42)]
    for _, top, _, _ in strips:
        words(draw, 40, top + 10, 40)
    lines, asked = transcribe(page, strips, [(40, t + 8, 1290, b - 4) for _, t, _, b in strips], lambda box: (f"line {box[1]}", True))
    assert asked == strips and lines == [f"line {box[1]}" for box in strips]


def test_a_reading_that_reached_the_limit_counts_as_cut_off():
    pixels = types.SimpleNamespace(pixel_values=types.SimpleNamespace(to=lambda device: None))

    def processor(images, return_tensors):
        return pixels

    processor.batch_decode = lambda tokens, skip_special_tokens: [" some text "]
    model = types.SimpleNamespace(generate=lambda pixels, max_new_tokens: np.zeros((1, 1 + min(wanted, max_new_tokens))))
    with patch.object(ocr, "recognizer", return_value=(processor, model, "cpu")), patch.dict(sys.modules, {"torch": types.SimpleNamespace(inference_mode=nullcontext)}):
        for wanted, ended in ((20, True), (500, False)):  # the model starts from one token that it did not write
            assert ocr.read_crops(sheet()[0], [(0, 0, 50, 20)]) == [("some text", ended)]
            assert ocr.recognize_crops(sheet()[0], [(0, 0, 50, 20)]) == ["some text"]


def test_an_upside_down_box_neither_crashes_the_import_nor_hides_text():
    page, good, bad = sheet()[0], (0, 0, 900, 40), (0, 200, 900, 190)
    quad = lambda box: [[box[0], box[1]], [box[2] - 1, box[1]], [box[2] - 1, box[3] - 1], [box[0], box[3] - 1]]
    for seen, expected in (([good], [good]), ([good, (0, 180, 900, 210)], [good, (0, 180, 900, 210)])):
        engine = types.SimpleNamespace(ocr=lambda *_, **__: [[(quad(box), ("x", 0.9)) for box in seen]])
        with patch.object(ocr, "ink_line_boxes", return_value=[good, bad]), patch.object(ocr, "detector", return_value=engine):
            assert ocr.detect_line_boxes(page) == expected
        with patch.object(ocr, "ink_line_boxes", return_value=None), patch.object(ocr, "detector", return_value=engine):
            assert ocr.detect_line_boxes(page) == seen, "no lines found from the ink"


def test_a_page_without_lines_stays_empty():
    assert transcribe(sheet()[0], [], [], None) == ([], [])


def test_the_new_layout_is_used_only_when_asked_for():
    page = sheet()[0]
    with patch.object(ocr, "detect_line_boxes", return_value=[(0, 0, 9, 9)]), patch.object(ocr, "find_text", return_value=[]), patch.object(ocr, "lines_on", return_value=[[(1, 1, 2, 2), (5, 1, 6, 2)]]):
        for setting, expected in (({}, [[(0, 0, 9, 9)]]), ({"DOOOODLE_OCR_LAYOUT": "paddle"}, [[(0, 0, 9, 9)]]), ({"DOOOODLE_OCR_LAYOUT": "pieces"}, [[(1, 1, 2, 2), (5, 1, 6, 2)]])):
            with patch.dict(os.environ, setting):
                assert ocr.detect_lines(page) == expected, setting


load_tests = function_tests(globals())

if __name__ == "__main__":
    unittest.main()
