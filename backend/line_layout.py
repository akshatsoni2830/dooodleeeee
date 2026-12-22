"""Whole-line segmentation from the ink itself, with a fallback to the general detector."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]
WIDE_GAP = 2.5  # in letter heights: more than any space between words
APART = 2.0  # in line heights: text further apart than this is read separately, as a list's numbers should be


def _ink(gray: np.ndarray) -> np.ndarray:
    """Return 1 where there is ink, after evening out shadows and paper colour."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    size = max(9, min(small.shape) // 12) | 1
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), size / 3), gray.shape[::-1])
    flat = np.clip(gray * 255.0 / np.maximum(paper, 1), 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_OTSU)
    return (flat < np.clip(threshold, 120, 205)).astype(np.uint8)


def _without_rules(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove ruled lines, margins and folds, which are straighter and much longer than any pen stroke.

    They lean a little on a photographed page, so look along a few directions close to level and upright.
    Also return where they were, so that their leftovers are not taken for writing.
    """
    height, width = ink.shape
    half = (cv2.resize(ink * 255, (width // 2, height // 2), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    rules = np.zeros_like(half)

    def lines(length: int, across: bool):
        for lean in np.arange(-0.12, 0.13, 0.04):
            drift = round(abs(lean) * length)
            line = np.zeros((drift + 1 | 1, length), np.uint8)
            cv2.line(line, (0, drift if lean < 0 else 0), (length - 1, 0 if lean < 0 else drift), 1)
            yield line if across else line.T.copy()

    for size, stroke, across in ((width, max(60, width // 9), True), (height, max(60, height // 5), False)):
        thick = cv2.dilate(half, np.ones((3, 1) if across else (1, 3), np.uint8))  # a thin line is never quite straight
        for line in lines(stroke // 2 | 1, across):
            rules |= cv2.morphologyEx(thick, cv2.MORPH_OPEN, line)
        # A faint line has small breaks. Look for those over a longer stretch, and keep any stroke that crosses it.
        crossing = cv2.morphologyEx(half, cv2.MORPH_OPEN, np.ones((4, 1) if across else (1, 4), np.uint8))
        for line in lines(size // 8 | 1, across):
            along = cv2.filter2D(thick.astype(np.float32), -1, line.astype(np.float32) / line.sum(), borderType=cv2.BORDER_CONSTANT)
            rules |= cv2.dilate((along > 0.85).astype(np.uint8), line[::-1, ::-1].copy()) & half & (1 - crossing)
    rules = cv2.dilate(cv2.resize(rules, (width, height), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8))
    return ink & (1 - rules), cv2.dilate(rules, np.ones((9, 9), np.uint8))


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


def ink_lines(page: Image.Image, pitch: float | None = None) -> list[list[Box]] | None:
    """Return the written lines, top to bottom, or None when the page is not plain writing.

    A line is a list of pieces from left to right, divided wherever there is a wide blank gap. pitch is the distance
    between lines, measured from the page unless it is given.
    """
    gray = np.asarray(page.convert("L"))
    height, width = gray.shape
    if height < 40 or width < 160:
        return None
    ink, ruled = _without_rules(_ink(gray))
    if not 0.0005 <= ink.mean() <= 0.25:
        return None
    count, labels, parts, centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    by_rule = np.bincount(labels[(ruled & ink) > 0], minlength=count)[1:]
    parts, centres = parts[1:], centres[1:]
    left, top, wide, high, area = parts.T
    on_edge = (left <= 1) | (top <= 1) | (left + wide >= width - 1) | (top + high >= height - 1)
    letters = area >= 40
    if letters.sum() < 3:
        return None
    # A joined-up word can also lie along a rule, but what is left of a rule is thin.
    rule_scrap = (by_rule == area) & (np.minimum(wide, high) < 0.4 * np.median(high[letters]))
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
    pitch = pitch or _line_pitch(profile, letter)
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
    lines = []
    for i, row in enumerate(rows_):
        mine = parts[(owner == i) & ~tall]
        above, below = row - 0.75 * pitch, row + 0.75 * pitch
        spans = [(x, max(y, above), x + w, min(y + h, below)) for x, y, w, h, _ in mine if y < below and y + h > above]
        for x, y, w, h, _ in parts[tall]:  # strokes that touch several lines are shared between them
            start, end = max(y, cuts[i]), min(y + h, cuts[i + 1])
            if end - start > 0.25 * pitch:
                columns = np.flatnonzero(ink[start:end, x:x + w].any(axis=0))
                if columns.size:
                    spans.append((x + columns[0], start, x + columns[-1] + 1, end))
        if not spans:
            continue
        pad, line, reach = 0.06 * letter, [], None
        for x0, y0, x1, y1 in sorted(spans):
            if line and x0 - reach <= WIDE_GAP * letter:
                reach = max(reach, x1)
                line[-1] = [line[-1][0], min(line[-1][1], y0), reach, max(line[-1][3], y1)]
            else:
                line.append([x0, y0, x1, y1])
                reach = x1
        lines.append([(max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(width, int(x1 + pad) + 1), min(height, int(y1 + pad) + 1))
                      for x0, y0, x1, y1 in line])
    return lines or None


def around(line: list[Box]) -> Box:
    return min(b[0] for b in line), min(b[1] for b in line), max(b[2] for b in line), max(b[3] for b in line)


def covers(lines: list[Box], found: list[Box]) -> bool:
    """Whether the lines include (almost) everything another detector found, without two of its lines in one."""
    total = inside = stacked = 0
    usual = np.median([box[3] - box[1] for box in found] or [0])
    for line in lines:
        held = [box for box in found if box[3] - box[1] > 0.5 * usual and min(box[2], line[2]) - max(box[0], line[0]) > 0.5 * (box[2] - box[0])
                and line[1] < (box[1] + box[3]) / 2 < line[3]]
        stacked += any(min(c, r) - max(a, l) > 0.5 * min(c - a, r - l) and t >= d - 0.2 * min(d - b, u - t)
                       for a, b, c, d in held for l, t, r, u in held)
    for left, top, right, bottom in found:
        total += (right - left) * (bottom - top)
        inside += max((max(0, min(right, r) - max(left, l)) * max(0, min(bottom, b) - max(top, t)) for l, t, r, b in lines), default=0)
    return inside >= 0.7 * total and stacked <= 0.1 * len(lines)


def spacing(found: list[Box]) -> float:
    """Distance between lines, going by the steps from each fragment to the next one below it."""
    middle = [(top + bottom) / 2 for _, top, _, bottom in found]
    below = [min((n - m for (c, _, d, _), n in zip(found, middle) if n - m > 0.5 * (bottom - top) and min(d, right) > max(c, left)), default=None)
             for (left, top, right, bottom), m in zip(found, middle)]
    return float(np.median([step for step in below if step] or [1.6 * np.median([box[3] - box[1] for box in found] or [1])]))


def rows(found: list[Box]) -> list[list[Box]]:
    """Join a detector's fragments that stand on the same written line, however wide the gap between them.

    Going left to right, a fragment continues the line whose last fragment is level with it. One that is not
    clearly closer to one line than to the next starts its own, so neighbouring lines are never joined.
    """
    pitch = spacing(found)
    lines: list[list[Box]] = []
    for left, top, right, bottom in sorted(found):
        free = [line for line in lines if left > line[-1][2] - 0.3 * min(right - left, line[-1][2] - line[-1][0])]
        away = sorted((abs(top + bottom - line[-1][1] - line[-1][3]) / 2, i) for i, line in enumerate(free))
        if away and away[0][0] < 0.4 * pitch:
            free[away[0][1]].append((left, top, right, bottom))
        else:
            lines.append([(left, top, right, bottom)])
    return sorted(lines, key=lambda line: float(np.median([(top + bottom) / 2 for _, top, _, bottom in line])))


def column_gap(found: list[Box]) -> tuple[int, int, int] | None:
    """Left and right edge of the gap between two columns, and where they start below any heading. None for one
    column, a list, or in doubt.

    Between columns the gap is narrow next to the text on both sides. In a list with numbers or meanings on the
    right, the gap is wider than the text beside it, and each row belongs together.
    """
    left, right = min((box[0] for box in found), default=0), max((box[2] for box in found), default=0)
    lines, best = rows(found), None
    for x in {box[2] for box in found}:
        if not 0.25 < (x - left) / (right - left) < 0.75:
            continue
        titles = 0  # lines at the top that run across the gap
        while titles < len(lines) and any(b[0] <= x < b[2] for b in lines[titles]):
            titles += 1
        body = [b for line in lines[titles:] for b in line]
        after = [b[0] for b in body if b[0] > x]
        if not after or sum(b[0] <= x < b[2] for b in body) > 0.05 * len(body):
            continue
        pairs = [(max(b[2] for b in line if b[2] <= x), min(b[0] for b in line if b[0] > x), line[0][0], line[-1][2])
                 for line in lines[titles:] if any(b[2] <= x for b in line) and any(b[0] > x for b in line)]
        if len(pairs) < max(3, 0.6 * (len(lines) - titles)):
            continue
        gap = np.median([b - a for a, b, _, _ in pairs])
        text = min(np.median([a - first for a, _, first, _ in pairs]), np.median([last - b for _, b, _, last in pairs]))
        rank = (-titles, min(after) - x)
        if gap < 1.4 * text and (best is None or rank > best[0]):
            top = (max(b[3] for line in lines[:titles] for b in line) + min(b[1] for b in body)) // 2 if titles else 0
            best = rank, (x, min(after), top)
    return best and best[1]


def is_blank(page: Image.Image, gap: tuple[int, int, int]) -> bool:
    """Whether the middle of a gap really has no writing. A detector that misses words sees gaps where there are none."""
    left, right, top = gap
    ink = _without_rules(_ink(np.asarray(page.convert("L"))))[0][top:]
    edge = (right - left) // 4
    text = np.flatnonzero(ink.any(axis=0))
    return text.size > 0 and ink[:, left + edge:right - edge].mean() < 0.35 * ink[:, text[0]:text[-1] + 1].mean()


def with_missed(lines: list[list[Box]], found: list[Box]) -> list[list[Box]]:
    """Put back what the detector found but the ink lines do not hold, such as words written across a fold."""
    lines = [list(line) for line in lines]
    middles = [np.median([(b + d) / 2 for _, b, _, d in line]) for line in lines]
    pitch = np.median(np.diff(sorted(middles))) if len(lines) > 1 else 1.6 * np.median([d - b for _, b, _, d in lines[0]])
    for box in sorted(found):
        left, top, right, bottom = box
        held = sum(max(0, min(right, c) - max(left, a)) * max(0, min(bottom, d) - max(top, b)) for line in lines for a, b, c, d in line)
        # Most of it is there already, or it is one box around parts of several lines.
        if held >= (0.1 if bottom - top > 1.3 * pitch else 0.6) * (right - left) * (bottom - top):
            continue
        i = int(np.argmin(np.abs(np.array(middles) - (top + bottom) / 2)))
        if abs(middles[i] - (top + bottom) / 2) >= 0.4 * pitch:
            lines.append([box])
            middles.append((top + bottom) / 2)
            continue
        touching = [piece for piece in lines[i] if min(right, piece[2]) > max(left, piece[0])]
        lines[i] = sorted([piece for piece in lines[i] if piece not in touching] + [around(touching + [box])])
    return [lines[i] for i in np.argsort(middles, kind="stable")]


def plain_lines(page: Image.Image, found: list[Box], pitch: float | None = None) -> list[list[Box]] | None:
    """ink_lines without the flat scraps that a ruled line or fold leaves where the detector saw no text."""
    lines = ink_lines(page, pitch)
    if lines is None:
        return None
    usual = np.median([d - b for line in lines for _, b, _, d in line])
    return [kept for line in lines if (kept := [(a, b, c, d) for a, b, c, d in line if d - b > 0.3 * usual
            or any(min(c, r) > max(a, l) and min(d, u) > max(b, t) for l, t, r, u in found)])]


def join_near(lines: list[list[Box]]) -> list[list[Box]]:
    """Join the pieces of a line that are close enough to be read together, which reads better than single words."""
    near = APART * np.median([bottom - top for line in lines for _, top, _, bottom in line] or [0])
    joined = []
    for line in lines:
        joined.append([line[0]])
        for piece in line[1:]:
            last = joined[-1][-1]
            joined[-1][-1:] = [around([last, piece])] if piece[0] - last[2] <= near else [last, piece]
    return joined


def lines_on(page: Image.Image, found: list[Box]) -> list[list[Box]]:
    """Written lines in reading order, each as its pieces from left to right. found is what a detector saw."""
    def finish(page: Image.Image, lines: list[list[Box]] | None, found: list[Box]) -> list[list[Box]]:
        for again in (False, True):
            if again:  # unevenly spaced lines can be measured wrongly, so go by the detector's
                lines = plain_lines(page, found, spacing(found))
            if lines and covers([around(line) for line in lines], found):
                return join_near(with_missed(lines, found))
        unseen = [(a, b, c, d) for line in lines or [] for a, b, c, d in line
                  if not any(min(c, r) > max(a, l) and min(d, u) > max(b, t) for l, t, r, u in found)]
        return join_near(rows(found + unseen))

    lines = plain_lines(page, found)
    gaps = (column_gap(boxes) for boxes in (found, [piece for line in lines or [] for piece in line]))
    split = next((gap for gap in gaps if gap and is_blank(page, gap)), None)
    if not split:
        return finish(page, lines, found)
    x, y = (split[0] + split[1]) // 2, split[2]
    both = []
    for left, top, right, bottom in ((0, 0, page.width, y), (0, y, x, page.height), (x, y, page.width, page.height)):
        if top == bottom:
            continue  # no heading
        inside = [(max(a, left) - left, max(b, top) - top, min(c, right) - left, min(d, bottom) - top) for a, b, c, d in found
                  if min(c, right) - max(a, left) > 0.5 * min(d - b, c - a) and top < (b + d) / 2 <= bottom]
        area = page.crop((left, top, right, bottom))
        part = finish(area, plain_lines(area, inside), inside)
        both += [[(a + left, b + top, c + left, d + top) for a, b, c, d in line] for line in part]
    return both
