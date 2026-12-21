"""Conservative full-line segmentation for clean single-column pages."""
from __future__ import annotations

import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]


def _runs(active: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    ids = np.flatnonzero(active)
    if not ids.size:
        return []
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > gap + 1) + 1)
    return [(int(group[0]), int(group[-1]) + 1) for group in groups]


def _has_gutter(ink: np.ndarray, bands: list[tuple[int, int]], left: int, right: int) -> bool:
    """Detect a central blank gutter separating text on most rows."""
    width = right - left
    lo, hi = left + int(width * 0.28), left + int(width * 0.72)
    if hi <= lo:
        return False
    gutter_min = max(5, round(width * 0.035))
    columns = ink.sum(axis=0)
    for start, end in _runs(columns[lo:hi] <= max(1, round(ink.shape[0] * 0.002))):
        a, b = start + lo, end + lo
        if b - a < gutter_min:
            continue
        rows_with_both = 0
        for top, bottom in bands:
            lower = max(4, round(int(ink[top:bottom].sum()) * 0.12))
            rows_with_both += (ink[top:bottom, left:a].sum() >= lower and
                               ink[top:bottom, b:right].sum() >= lower)
        if rows_with_both >= max(3, np.ceil(len(bands) * 0.65)):
            return True
    return False


def clean_single_column_boxes(page: Image.Image) -> list[Box] | None:
    """Return full line rectangles, or None to keep the general detector."""
    pixels = np.asarray(page.convert("L"))
    height, width = pixels.shape
    if height < 100 or width < 160:
        return None
    p20, median, p90 = np.percentile(pixels[::4, ::4], (20, 50, 90))
    if median < 215 or p90 - p20 > 38:
        return None
    ink = pixels <= min(180, median - 55)
    coverage = float(ink.mean())
    if not 0.004 <= coverage <= 0.18:
        return None

    row_counts = ink.sum(axis=1)
    if row_counts.max() >= width * 0.58:  # ruled sheets, tables or other solid strokes
        return None
    bands = _runs(row_counts >= max(4, round(width * 0.008)), gap=max(1, round(width * 0.003)))
    if not 3 <= len(bands) <= 100:
        return None
    sizes = np.array([bottom - top for top, bottom in bands])
    typical = float(np.median(sizes))
    if typical < 7 or sizes.min() < typical * 0.47 or sizes.max() > typical * 1.7:
        return None
    centers = [(top + bottom) / 2 for top, bottom in bands]
    pitch = np.diff(centers)
    typical_pitch = float(np.median(pitch))
    if pitch.min() < typical * 0.9 or pitch.max() > 2.15 * typical_pitch:
        return None

    boxes = []
    for i, (top, bottom) in enumerate(bands):
        pad_y = max(1, round(typical * 0.055))
        upper = (bands[i - 1][1] + top) // 2 if i else 0
        lower = (bottom + bands[i + 1][0]) // 2 if i + 1 < len(bands) else height
        top, bottom = max(upper, top - pad_y), min(lower, bottom + pad_y)
        support = ink[top:bottom].sum(axis=0)
        xs = np.flatnonzero(support >= max(1, round(typical * 0.025)))
        if xs.size < max(12, typical * 0.8):
            return None
        pad_x = max(1, round(typical * 0.05))
        boxes.append((max(0, int(xs[0]) - pad_x), top,
                      min(width, int(xs[-1]) + 1 + pad_x), bottom))

    lefts = [b[0] for b in boxes]
    left, right = min(lefts), max(b[2] for b in boxes)
    widest = max(b[2] - b[0] for b in boxes)
    if widest < width * 0.42 or max(lefts) - left > width * 0.16:
        return None
    if sum(int(ink[t:b, l:r].sum()) for l, t, r, b in boxes) < 0.93 * int(ink.sum()):
        return None
    if _has_gutter(ink, bands, left, right):
        return None
    return boxes
