"""Turning sideways and upside-down pages, with stand-ins for the OCR models."""
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from api_fixture import app, files, fresh, function_tests, rows, send  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
with patch.dict(sys.modules, {"torch": sys.modules.get("torch", types.ModuleType("torch"))}):
    from backend import ocr

TURNS = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)


def page(kind="RGB"):
    """Five bars for lines of text, each with a white mark near its start so that its direction can be told."""
    image = Image.new(kind, (400, 500), "white")
    draw = ImageDraw.Draw(image)
    for i in range(5):
        draw.rectangle((40, 40 + 90 * i, 340 - 20 * i, 70 + 90 * i), fill="black")
        draw.rectangle((50, 48 + 90 * i, 70, 62 + 90 * i), fill="white")
    return image


def bars(image):
    ink = np.asarray(image) < 128
    found = []
    for axis in (0, 1):  # bars that lie across the page, then bars that stand on end
        edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=1 - axis), False]))
        if len(edges) == 10:
            for start, end in edges.reshape(5, 2):
                other = np.flatnonzero(ink[start:end].any(axis=0) if axis == 0 else ink[:, start:end].any(axis=1))
                across = (int(other[0]), int(start), int(other[-1]) + 1, int(end))
                found.append(across if axis == 0 else (across[1], across[0], across[3], across[2]))
    return found


def read(crop):
    ink = np.asarray(crop) < 128
    return ("a line of text", 0.9) if ink[:, :len(ink[0]) // 2].mean() < ink[:, len(ink[0]) // 2:].mean() else ("e 1", 0.4)


def same(a, b):
    return a.size == b.size and ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None


def test_every_quarter_turn_is_undone_and_an_upright_page_is_untouched():
    for kind in ("RGB", "L"):
        with patch.object(ocr, "find_text", bars), patch.object(ocr, "read_english", read):
            assert same(ocr.upright(page(kind)), page(kind))
            for turn in TURNS:
                assert same(ocr.upright(page(kind).transpose(turn)), page(kind)), turn


def test_a_page_is_left_alone_when_it_is_not_clear_which_way_is_up():
    for find, reader in ((lambda image: [], read), (bars, lambda crop: ("same", 0.9)), (bars, lambda crop: ("", 0.0))):
        with patch.object(ocr, "find_text", find), patch.object(ocr, "read_english", reader):
            for image in (page(), *map(page().transpose, TURNS), Image.new("RGB", (400, 500), "white")):
                assert same(ocr.upright(image), image)


def test_the_cameras_own_orientation_mark_is_applied_only_once():
    data, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = 6  # stored on its side, to be shown turned clockwise
    page().transpose(Image.Transpose.ROTATE_90).save(data, "PNG", exif=exif)
    for more in (None, Image.Transpose.ROTATE_180):
        photo = Image.open(io.BytesIO(data.getvalue()))
        if more is not None:
            photo = photo.transpose(more)  # keeps the mark, so it now shows the page upside down
        with patch.object(ocr, "find_text", bars), patch.object(ocr, "read_english", read):
            turned = ocr.upright(photo)
        assert same(turned, page()) and same(ocr.ImageOps.exif_transpose(turned), page())


def test_preview_and_text_are_turned_but_the_stored_original_is_not():
    for mode, reader in (("text", "transcribe"), ("code", "transcribe_code")):
        client, seen = fresh(), []
        data = io.BytesIO()
        page().transpose(Image.Transpose.ROTATE_90).save(data, "PNG")
        with patch.object(app, "upright", lambda image: image.transpose(Image.Transpose.ROTATE_270)), patch.object(app, reader, lambda image: seen.append(image.size) or ["a line"]):
            response = client.post("/notes", data={"scan": (io.BytesIO(data.getvalue()), "scan.png"), "mode": mode})
        assert response.status_code == 201 and seen == [(400, 500)]
        original, preview = files()
        assert original.read_bytes() == data.getvalue()
        assert same(Image.open(preview), page()) and rows("SELECT content FROM blocks") == [("a line",)]


load_tests = function_tests(globals())

if __name__ == "__main__":
    unittest.main()
