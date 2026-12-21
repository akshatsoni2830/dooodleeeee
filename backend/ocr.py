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
    from .line_layout import covers, ink_line_boxes, straighten, tilt, turn
    from .punctuation import close_punctuation
except ImportError:  # Supports `python backend/app.py`.
    from line_layout import covers, ink_line_boxes, straighten, tilt, turn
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
        lines = ink_line_boxes(page)
        if lines and covers(lines, boxes):  # never give up text that Paddle did find
            return lines
    return boxes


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
    return [text for text in recognize_crops(page, detect_line_boxes(page)) if text]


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
        read = detector().ocr(np.asarray(source.crop(box).convert("RGB")), det=False, cls=False)[0]
        lines.append(read[0][0] if read else "")
    return lines
