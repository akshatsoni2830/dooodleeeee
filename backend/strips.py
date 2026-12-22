"""Checks on the strip of page cut out for a line, before and after it is read.

The handwriting reader always answers. Given a table top, blank paper or two words a page width apart, it makes text up.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

try:
    from .line_layout import Box
    from .piece_layout import around, rows
except ImportError:  # Supports `python backend/app.py`.
    from line_layout import Box
    from piece_layout import around, rows

WIDE = 6.0  # in line heights: a blank gap this wide shrinks the words beside it too much to be read


def within(strip: Box, found: list[Box]) -> list[Box]:
    """The boxes whose middle lies in a strip, cut to fit it."""
    left, top, right, bottom = strip
    return [(max(a, left), max(b, top), min(c, right), min(d, bottom)) for a, b, c, d in found
            if left < (a + c) / 2 < right and top < (b + d) / 2 < bottom]


def unmerge(strip: Box, seen: list[Box]) -> list[Box]:
    """Cut a strip between lines that the detector saw one above the other in it. The reader would only read one of them."""
    left, first, right, last = strip
    tallest, edge = max((box[3] - box[1] for box in seen), default=0), 0.05 * (last - first)
    seen = [box for box in seen if (box[1] - first > edge and last - box[3] > edge) or box[2] - box[0] > 0.5 * (right - left)
            or box[3] - box[1] > 0.8 * tallest]  # the rest are parts of letters that peek in from a neighbour
    usual = np.median([box[3] - box[1] for box in seen] or [0])
    lines = [around(row) for row in rows([box for box in seen if box[3] - box[1] > 0.5 * usual])]
    cuts = [(above[3] + below[1]) // 2 for above, below in zip(lines, lines[1:])
            if below[1] >= above[3] - 0.2 * min(above[3] - above[1], below[3] - below[1])
            and min(above[2], below[2]) - max(above[0], below[0]) > 0.5 * min(above[2] - above[0], below[2] - below[0])]
    edges = [first, *cuts, last]
    return [(left, top, right, bottom) for top, bottom in zip(edges, edges[1:]) if top < bottom]


def parts(ink: np.ndarray, box: Box) -> list[Box]:
    """Cut a strip at its wide blank gaps. Everything with ink stays in one of the parts."""
    left, top, right, bottom = box
    inked = np.flatnonzero(ink[top:bottom, left:right].sum(axis=0) > 1)
    cuts = np.flatnonzero(np.diff(inked) > WIDE * (bottom - top))
    if not cuts.size:
        return [box]
    pad = (bottom - top) // 4
    return [(max(left, left + int(group[0]) - pad), top, min(right, left + int(group[-1]) + 1 + pad), bottom) for group in np.split(inked, cuts + 1)]


def like_writing(ink: np.ndarray, box: Box) -> bool:
    """Whether the ink is spread like a line of writing: letter-sized parts, mostly along the middle of the strip.

    Desk texture is darker and reaches the edges of the strip. Leftovers of ruled lines and folds are fainter or flatter.
    """
    left, top, right, bottom = box
    strip = ink[top:bottom, left:right]
    height, width = strip.shape
    if not 0.03 < strip.mean() < 0.3 or strip[height // 4:height - height // 4].sum() < 0.7 * strip.sum():
        return False
    _, _, found, _ = cv2.connectedComponentsWithStats(strip, connectivity=8)
    letters = found[1:][found[1:, 4] >= max(12, 0.002 * height * height)]
    return len(letters) >= 0.4 * width / height and np.median(letters[:, 3]) >= 0.15 * height


def looping(text: str) -> bool:
    """The same one to three words four times in a row, or a long run of one character."""
    return bool(re.search(r"(?<!\S)(\S+(?: \S+){0,2})(?: \1){3}(?!\S)|(\S)\2{11}", text))
