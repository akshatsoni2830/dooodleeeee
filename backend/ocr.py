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
    from .line_layout import around, lines_on, straighten, tilt, turn
    from .punctuation import close_punctuation
except ImportError:  # Supports `python backend/app.py`.
    from line_layout import around, lines_on, straighten, tilt, turn
    from punctuation import close_punctuation


class ModelUnavailable(RuntimeError):
    pass


def clean_page(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("L")
    return ImageEnhance.Contrast(image).enhance(1.5)


BASE_MODEL = "microsoft/trocr-small-handwritten"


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


def detect_lines(page: Image.Image) -> list[list[tuple[int, int, int, int]]]:
    """Written lines in reading order, each as its pieces from left to right with wide gaps between them."""
    if os.environ.get("DOOOODLE_OCR_LAYOUT") == "paddle":
        return [[box] for box in sorted(find_text(page), key=lambda box: (box[1], box[0]))]
    return lines_on(page, find_text(page))


def detect_line_boxes(page: Image.Image) -> list[tuple[int, int, int, int]]:
    return [around(line) for line in detect_lines(page)]


def recognize_crops(
    page: Image.Image, boxes: list[tuple[int, int, int, int]]
) -> list[str]:
    """Recognize each crop, preserving empty outputs for diagnostic accounting."""
    import torch

    processor, model, device = recognizer()
    lines = []
    for box in boxes:
        crop = page.crop(box).convert("RGB")
        pixels = processor(images=crop, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode():
            tokens = model.generate(pixels, max_new_tokens=96)
        lines.append(close_punctuation(processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()))
    return lines


def transcribe(image: Image.Image) -> list[str]:
    page = straighten(clean_page(image))
    lines = detect_lines(page)
    read = iter(recognize_crops(page, [piece for line in lines for piece in line]))
    return [text for line in lines if (text := " ".join(filter(None, [next(read) for _ in line])))]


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
