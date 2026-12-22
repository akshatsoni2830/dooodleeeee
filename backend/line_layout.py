"""Whole-line segmentation from the ink itself, with a fallback to the general detector."""
from __future__ import annotations

import cv2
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


def _ink(gray: np.ndarray) -> np.ndarray:
    """Return 1 where there is ink, after evening out shadows and paper colour."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    size = max(9, min(small.shape) // 12) | 1
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), size / 3), gray.shape[::-1])
    flat = np.clip(gray * 255.0 / np.maximum(paper, 1), 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_OTSU)
    return (flat < np.clip(threshold, 120, 205)).astype(np.uint8)


def _without_rules(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove ruled lines and margins, which are much longer than any pen stroke.

    Also return which pixel rows and columns held one, so that its leftovers are not taken for writing.
    """
    height, width = ink.shape
    clean = ink.copy()
    ruled = []
    for axis, size in ((1, (1, max(60, width // 9))), (0, (max(60, height // 5), 1))):
        rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(size, np.uint8))
        clean &= 1 - cv2.dilate(rules, np.ones((3, 3), np.uint8))
        ruled.append(np.convolve(rules.mean(axis=axis) > 0.25, np.ones(13), "same") > 0)
    return clean, ruled[0], ruled[1]


def _smooth(profile: np.ndarray, sigma: float) -> np.ndarray:
    radius = int(3 * sigma) + 1
    kernel = np.exp(-np.arange(-radius, radius + 1) ** 2 / (2 * sigma * sigma))
    return np.convolve(np.pad(profile, radius), kernel / kernel.sum(), "valid")


def tilt(page: Image.Image) -> float:
    """Degrees to turn the page to undo a small, clearly measurable tilt, or 0 when in doubt."""
    gray = np.asarray(page.convert("L"))
    if min(gray.shape) < 100:
        return 0.0
    scale = 700 / max(gray.shape)
    small = cv2.resize(_ink(gray) * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = small.shape

    def sharpness(angle: float) -> float:  # rows of text give the sharpest row profile when level
        turn = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        rows = cv2.warpAffine(small, turn, (width, height)).sum(axis=1, dtype=np.float64)
        return float((np.diff(rows) ** 2).sum())

    best = max(np.arange(-6, 6.1, 0.5), key=sharpness)
    best = max(np.arange(best - 0.4, best + 0.41, 0.1), key=sharpness)
    if not 0.4 <= abs(best) < 6 or sharpness(best) <= 1.25 * sharpness(0):
        return 0.0
    return float(best)


def turn(page: Image.Image, degrees: float) -> Image.Image:
    if not degrees:
        return page
    return page.rotate(degrees, Image.BICUBIC, expand=True, fillcolor=int(np.median(np.asarray(page))) if page.mode == "L" else None)


def straighten(page: Image.Image) -> Image.Image:
    return turn(page, tilt(page))


def _line_pitch(profile: np.ndarray, letter: float) -> float:
    """Distance between lines: the shortest spacing at which the page clearly repeats."""
    centred = _smooth(profile, max(1.5, 0.18 * letter))
    centred = centred - centred.mean()
    lags = np.arange(int(0.8 * letter), int(min(5 * letter, len(profile) * 0.6)))
    if len(lags) > 3 and centred.var() > 0:
        repeat = np.array([(centred[:-lag] * centred[lag:]).mean() for lag in lags]) / centred.var()
        tops = [i for i in range(1, len(repeat) - 1) if repeat[i - 1] <= repeat[i] > repeat[i + 1] and repeat[i] > 0.15]
        if tops:
            strongest = max(repeat[i] for i in tops)
            return float(lags[next(i for i in tops if repeat[i] >= 0.8 * strongest)])
    return 1.9 * letter


def ink_line_boxes(page: Image.Image) -> list[Box] | None:
    """Return one box per written line, top to bottom, or None when the page is not one plain column."""
    gray = np.asarray(page.convert("L"))
    height, width = gray.shape
    if height < 40 or width < 160:
        return None
    ink, ruled_rows, ruled_columns = _without_rules(_ink(gray))
    if not 0.0005 <= ink.mean() <= 0.25:
        return None
    _, _, parts, centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    parts, centres = parts[1:], centres[1:]
    left, top, wide, high, area = parts.T
    on_edge = (left <= 1) | (top <= 1) | (left + wide >= width - 1) | (top + high >= height - 1)
    rows_before, columns_before = np.r_[0, np.cumsum(ruled_rows)], np.r_[0, np.cumsum(ruled_columns)]
    rule_scrap = ((rows_before[top + high] - rows_before[top] == high) |
                  (columns_before[left + wide] - columns_before[left] == wide))
    letters = area >= 40
    if letters.sum() < 3:
        return None
    speck = area < max(12, 0.012 * np.median(high[letters]) ** 2)
    keep = ~speck & ~rule_scrap & ~(on_edge & (high > 0.12 * height))
    parts, centres = parts[keep], centres[keep]
    body = parts[(parts[:, 4] >= 40) & (parts[:, 3] < 0.3 * height)]
    if len(body) < 3:
        return None
    by_height = body[np.argsort(body[:, 3])]
    share = np.cumsum(by_height[:, 2])
    letter = float(by_height[np.searchsorted(share, share[-1] / 2), 3])  # typical height, weighted by width

    profile = ink.sum(axis=1).astype(np.float64)
    pitch = _line_pitch(profile, letter)
    smooth = _smooth(profile, max(1.5, 0.13 * pitch))
    floor = 0.012 * np.sqrt(width * letter)
    peaks = [i for i in range(1, height - 1) if smooth[i - 1] <= smooth[i] > smooth[i + 1] and smooth[i] > floor]
    rows: list[int] = []
    for peak in sorted(peaks, key=lambda i: -smooth[i]):
        if all(abs(peak - row) >= 0.55 * pitch for row in rows):
            rows.append(peak)
    if not rows:
        return None

    def owners(rows: np.ndarray) -> np.ndarray:
        return np.abs(centres[:, 1][:, None] - rows[None]).argmin(axis=1)

    # A real line has ink of its own. Tails of g, y or f make faint rows squeezed under a line; drop those.
    rows_ = np.array(sorted(rows))
    while len(rows_) > 1:
        owner = owners(rows_)
        own = np.array([parts[owner == i, 4].sum() for i in range(len(rows_))])
        strong = np.diff(rows_[own >= 0.3 * np.median(own)])
        nearest = np.minimum(np.diff(rows_, prepend=-np.inf), np.diff(rows_, append=np.inf))
        squeezed = nearest < 0.7 * (np.median(strong) if strong.size else pitch)
        weak = np.flatnonzero((own < 0.03 * np.median(own)) | (squeezed & (own < 0.3 * np.median(own))))
        if not weak.size:
            break
        rows_ = np.delete(rows_, weak[own[weak].argmin()])
    if len(rows_) > 2:
        pitch = float(np.median(np.diff(rows_)))

    tall = parts[:, 3] > 1.35 * pitch
    if ((parts[:, 3] > 2.2 * pitch) & (parts[:, 2] > 2 * pitch)).any():
        return None  # a diagram, box or table rather than writing
    owner = owners(rows_)
    cuts = np.r_[0, (rows_[1:] + rows_[:-1]) / 2, height].astype(int)
    boxes = []
    for i, row in enumerate(rows_):
        mine = parts[(owner == i) & ~tall]
        spans = [(x, max(y, row - 0.75 * pitch), x + w, min(y + h, row + 0.75 * pitch)) for x, y, w, h, _ in mine]
        for x, y, w, h, _ in parts[tall]:  # strokes that touch several lines are shared between them
            start, end = max(y, cuts[i]), min(y + h, cuts[i + 1])
            if end - start > 0.25 * pitch:
                columns = np.flatnonzero(ink[start:end, x:x + w].any(axis=0))
                if columns.size:
                    spans.append((x + columns[0], start, x + columns[-1] + 1, end))
        if not spans:
            continue
        x0, y0, x1, y1 = min(s[0] for s in spans), min(s[1] for s in spans), max(s[2] for s in spans), max(s[3] for s in spans)
        pad = 0.06 * letter
        boxes.append((max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(width, int(x1 + pad) + 1), min(height, int(y1 + pad) + 1)))
    if not boxes:
        return None
    bands = [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]
    if len(bands) >= 3 and _has_gutter(ink.astype(bool), bands, min(b[0] for b in boxes), max(b[2] for b in boxes)):
        return None
    return boxes


def covers(lines: list[Box], found: list[Box]) -> bool:
    """Whether the lines include (almost) everything another detector found."""
    total = inside = 0
    for left, top, right, bottom in found:
        total += (right - left) * (bottom - top)
        inside += max((max(0, min(right, r) - max(left, l)) * max(0, min(bottom, b) - max(top, t)) for l, t, r, b in lines), default=0)
    return inside >= 0.7 * total
