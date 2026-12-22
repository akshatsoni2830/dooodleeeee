from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # broken/unused TF install crashes transformers' backend auto-detect

import torch  # noqa: F401  must load before paddleocr: paddleocr pulls torch in transitively via
# albumentations, and if paddle's DLL search path gets set up first, that later torch import fails
# with "WinError 127" on torch/lib/shm.dll. Importing torch here first avoids the conflict entirely.

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

try:
    from .line_layout import _ink, _without_rules, covers, ink_line_boxes, straighten, tilt, turn
    from .piece_layout import around, join_near, lines_on, rows
    from .punctuation import close_punctuation
    from .strips import like_writing, looping, parts, unmerge, within
except ImportError:  # Supports `python backend/app.py`.
    from line_layout import _ink, _without_rules, covers, ink_line_boxes, straighten, tilt, turn
    from piece_layout import around, join_near, lines_on, rows
    from punctuation import close_punctuation
    from strips import like_writing, looping, parts, unmerge, within


class ModelUnavailable(RuntimeError):
    pass


def clean_page(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("L")
    return ImageEnhance.Contrast(image).enhance(1.5)


BASE_MODEL = "microsoft/trocr-small-handwritten"
MOST_TOKENS = 96  # far more than a line of writing needs


@lru_cache(maxsize=1)
def recognizer():
    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        custom = Path(__file__).parent / "models" / "trocr-custom"
        # Fine-tune with backend/training/train.py on your own note manifests to specialize this;
        # microsoft/trocr-small-handwritten alone already scores ~6% CER on IAM (see DATASET_PROTOCOL.md
        # on why re-training it on IAM itself made accuracy worse, not better).
        source = str(custom) if custom.exists() else BASE_MODEL
        processor = TrOCRProcessor.from_pretrained(source)
        model = VisionEncoderDecoderModel.from_pretrained(source)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        return processor, model, device
    except Exception as exc:
        raise ModelUnavailable("Handwriting model failed to load. Install backend requirements.") from exc


@lru_cache(maxsize=1)
def detector():
    try:
        from paddleocr import PaddleOCR
        import logging
        logging.getLogger("ppocr").setLevel(logging.ERROR)
        return PaddleOCR(lang="en")
    except Exception as exc:
        raise ModelUnavailable("PaddleOCR is unavailable. Install backend requirements.") from exc


def find_text(page: Image.Image) -> list[tuple[int, int, int, int]]:
    """Boxes around the pieces of text that Paddle finds, including faint ones that its own reader would drop."""
    corners = [np.asarray(quad, dtype=int) for quad in detector().ocr(np.asarray(page.convert("RGB")), rec=False, cls=False)[0] or []]
    return [(*map(int, quad.min(axis=0)), *map(int, quad.max(axis=0) + 1)) for quad in corners]


def read_english(crop: Image.Image) -> tuple[str, float]:
    """Read one line with the English recognizer that PaddleOCR already loads."""
    read = detector().ocr(np.asarray(crop.convert("RGB")), det=False, cls=False)[0]
    return read[0] if read else ("", 0.0)


def upright(photo: Image.Image) -> Image.Image:
    """Turn a sideways or upside-down page so that its writing can be read. When in doubt, leave it as it is.

    Text found along the page's height means that it lies on its side. Which way is up is settled by reading the
    longest pieces both ways: a page is turned only if that gives clearly more text.
    """
    def wide(page: Image.Image) -> list[tuple[int, int, int, int]]:
        return sorted((box for box in find_text(page) if box[2] - box[0] > 1.5 * (box[3] - box[1])), key=lambda box: box[0] - box[2])

    def much(boxes: list[tuple[int, int, int, int]]) -> int:
        return sum((right - left) ** 2 for left, _, right, _ in boxes)

    photo = ImageOps.exif_transpose(photo)
    page = clean_page(clean_page(photo))
    boxes, quarter = wide(page), page.transpose(Image.Transpose.ROTATE_90)
    sideways = wide(quarter)
    if on_side := much(sideways) > 1.5 * much(boxes):
        page, boxes = quarter, sideways
    now = after = 0.0
    for box in boxes[:12]:
        crop = page.crop(box)
        for flipped in (False, True):
            text, sure = read_english(crop.transpose(Image.Transpose.ROTATE_180) if flipped else crop)
            now, after = now + len(text) * sure * (not flipped), after + len(text) * sure * flipped
    if after > 1.15 * now + 2:
        return photo.transpose(Image.Transpose.ROTATE_270 if on_side else Image.Transpose.ROTATE_180)
    if on_side and now > 1.15 * after + 2:
        return photo.transpose(Image.Transpose.ROTATE_90)
    return photo


def detect_line_boxes(page: Image.Image) -> list[tuple[int, int, int, int]]:
    """Use whole lines found from the ink; keep Paddle's boxes and order when they are not a safe choice."""
    found = detector().ocr(np.asarray(page.convert("RGB")), cls=True)[0] or []
    boxes = []
    for item in found:
        points = np.asarray(item[0], dtype=int)
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        boxes.append((int(left), int(top), int(right + 1), int(bottom + 1)))
    if os.environ.get("DOOOODLE_OCR_LAYOUT") != "paddle":
        lines = [line for line in ink_line_boxes(page) or [] if line[1] < line[3]]  # crowded rows can end above their own top
        if lines and covers(lines, boxes):  # never give up text that Paddle did find
            return lines
    return boxes


def detect_lines(page: Image.Image) -> list[list[tuple[int, int, int, int]]]:
    """Lines to read, each as its pieces from left to right. DOOOODLE_OCR_LAYOUT=pieces tries the experimental layout."""
    if os.environ.get("DOOOODLE_OCR_LAYOUT") == "pieces":
        return lines_on(page, find_text(page))
    return [[box] for box in detect_line_boxes(page)]


def read_crops(
    page: Image.Image, boxes: list[tuple[int, int, int, int]]
) -> list[tuple[str, bool]]:
    """Read each crop with the handwriting model. Also tell whether it came to an end, rather than being cut off."""
    import torch

    processor, model, device = recognizer()
    lines = []
    for box in boxes:
        crop = page.crop(box).convert("RGB")
        pixels = processor(images=crop, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode():
            tokens = model.generate(pixels, max_new_tokens=MOST_TOKENS)
        text = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        lines.append((close_punctuation(text), tokens.shape[-1] <= MOST_TOKENS))
    return lines


def recognize_crops(
    page: Image.Image, boxes: list[tuple[int, int, int, int]]
) -> list[str]:
    """Recognize each crop, preserving empty outputs for diagnostic accounting."""
    return [text for text, _ in read_crops(page, boxes)]


def look_closer(page: Image.Image, ink: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """What the detector finds in a strip on its own, at sizes it is good at.

    On a whole page it misses some large or widely spaced handwriting. Folds, or several lines in a strip, need the larger sizes.
    """
    if ink[box[1]:box[3], box[0]:box[2]].mean() < 0.005:
        return []  # on blank paper it sees things
    strip = page.crop(box)
    for height, share in ((24, 0.1), (64, 0.1), (32, 0.3), (48, 0.3)):  # share of the width that has to be text
        scale = min(height / strip.height, 860 / strip.width)
        small = strip.resize((max(1, round(strip.width * scale)), max(1, round(strip.height * scale))), Image.LANCZOS)
        alone = Image.new("L", (small.width + 100, 160), int(np.percentile(np.asarray(small), 80)))
        down = 80 - small.height // 2
        alone.paste(small, (50, down))
        found = find_text(alone)
        if sum(right - left for left, _, right, _ in found) > share * small.width:
            return [(int(box[0] + (a - 50) / scale), int(box[1] + (b - down) / scale), int(box[0] + (c - 50) / scale), int(box[1] + (d - down) / scale)) for a, b, c, d in found]
    return []


def read_line(page: Image.Image, ink: np.ndarray, line: list[tuple[int, int, int, int]], found: list[tuple[int, int, int, int]]) -> list[str]:
    """Text of a line, or of several if they were cut out as one. An empty string stands for something that could not be read."""
    def read(box: tuple[int, int, int, int]) -> str:
        text, ended = read_crops(page, [box])[0]
        return text if ended and not looping(text) else ""

    texts, unread = [""], False
    for piece in line:
        for i, strip in enumerate(unmerge(piece, within(piece, found) or look_closer(page, ink, piece))):
            if i:
                texts.append("")
            for box in parts(ink, strip):
                seen = within(box, found) or look_closer(page, ink, box)
                if not seen and not like_writing(ink, box):
                    unread = True
                elif text := read(box):
                    texts[-1] = f"{texts[-1]} {text}".strip()
                else:  # it ran on: read only what the detector saw, one line at a time
                    again = [[read(part) for part in row] for row in join_near(rows(seen))]
                    unread = unread or not again or not all(map(all, again))
                    again = [" ".join(filter(None, row)) for row in again]
                    texts[-1:] = [" ".join(filter(None, (texts[-1], *again[:1]))), *again[1:]]
    return [text for text in texts if text] + [""] * unread


def transcribe(image: Image.Image) -> list[str]:
    """Lines of text in reading order. An empty line marks a place that could not be read."""
    page = straighten(clean_page(image))
    lines = detect_lines(page)
    if not lines:
        return []
    ink = _without_rules(_ink(np.asarray(page)))[0]
    boxes, owned = [around(line) for line in lines], [[] for _ in lines]
    for box in find_text(page):  # strips overlap, so give each piece of text to the nearest one that holds it
        holds = [i for i, strip in enumerate(boxes) if within(strip, [box])]
        if holds:
            owned[min(holds, key=lambda i: abs(boxes[i][1] + boxes[i][3] - box[1] - box[3]))].append(box)
    texts = [text for line, found in zip(lines, owned) for text in read_line(page, ink, line, found)]
    return [text for text, before in zip(texts, ["some text", *texts]) if text or before]  # one mark for each unread place


def transcribe_code(photo: Image.Image, *, boosted: bool = False) -> list[str]:
    """Experimental: read each line with the English recognizer that PaddleOCR already loads.

    Takes the page before clean_page. Lines are found on the cleaned page, as for handwriting, but read from
    the untouched photo, because this recognizer does worse on boosted contrast. boosted=True reads the cleaned
    page instead, as the first version did, for comparisons.

    Text is returned exactly as read, with no spacing or syntax repair. A line that cannot be read stays in
    its place as an empty string, and uncertain lines are kept.
    """
    page = clean_page(clean_page(photo))
    degrees = tilt(page)
    page = turn(page, degrees)
    source = page if boosted else turn(ImageOps.exif_transpose(photo).convert("L"), degrees)
    lines = []
    for box in detect_line_boxes(page):
        lines.append(read_english(source.crop(box))[0])
    return lines
