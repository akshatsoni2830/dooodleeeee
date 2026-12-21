"""Separate full-page OCR errors from line detection, order and recognition errors."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Sequence

from .evaluate_pages import Page, build_report, normalize, parse_page, read_records

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Line:
    box: Box
    text: str


@dataclass(frozen=True)
class AnnotatedPage:
    page: Page
    lines: list[Line]


@dataclass(frozen=True)
class OCRResult:
    detected_boxes: list[Box]
    detected_text: list[str]
    oracle_text: list[str]


def load_annotated_pages(manifest: Path) -> list[AnnotatedPage]:
    result = []
    for page_id, row in read_records(manifest):
        page = parse_page(page_id, row, manifest.parent)
        raw_lines = row.get("lines")
        if not isinstance(raw_lines, list):
            raise ValueError(f"Page {page_id!r}: expected a lines array in reading order")
        lines = []
        for i, raw in enumerate(raw_lines, 1):
            if not isinstance(raw, dict):
                raise ValueError(f"Page {page_id!r}, line {i}: expected an object")
            box, text = raw.get("box"), raw.get("text")
            if (not isinstance(box, list) or len(box) != 4 or
                    any(type(v) is not int for v in box)):
                raise ValueError(f"Page {page_id!r}, line {i}: expected four integer box coordinates")
            left, top, right, bottom = box
            if not (0 <= left < right and 0 <= top < bottom):
                raise ValueError(f"Page {page_id!r}, line {i}: invalid or empty box")
            if not isinstance(text, str) or not normalize(text):
                raise ValueError(f"Page {page_id!r}, line {i}: expected nonempty text")
            lines.append(Line((left, top, right, bottom), text))
        if normalize(page.text) != normalize("\n".join(line.text for line in lines)):
            raise ValueError(f"Page {page_id!r}: page text must match the labeled lines in reading order")
        result.append(AnnotatedPage(page, lines))
    return result


def iou(a: Box, b: Box) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    ) if intersection else 0.0


def match_lines(detected: list[Box], truth: list[Box], threshold: float) -> dict[int, int]:
    """Maximum number of one-to-one IoU-qualified matches, with deterministic ties."""
    neighbors = []
    for candidate in detected:
        overlaps = [(iou(candidate, box), index) for index, box in enumerate(truth)]
        neighbors.append([
            index for overlap, index in sorted(overlaps, key=lambda pair: (-pair[0], pair[1]))
            if overlap >= threshold
        ])
    by_truth: dict[int, int] = {}

    def assign(candidate: int, seen: set[int]) -> bool:
        for label in neighbors[candidate]:
            if label in seen:
                continue
            seen.add(label)
            if label not in by_truth or assign(by_truth[label], seen):
                by_truth[label] = candidate
                return True
        return False

    for candidate in range(len(detected)):
        assign(candidate, set())
    return {candidate: label for label, candidate in by_truth.items()}


def line_counts(detected: list[Box], truth: list[Box], threshold: float) -> dict[str, int]:
    matches = match_lines(detected, truth, threshold)
    ordered = [matches[i] for i in sorted(matches)]
    return {
        "detected_lines": len(detected),
        "reference_lines": len(truth),
        "matched_lines": len(matches),
        "matched_line_pairs": len(ordered) * (len(ordered) - 1) // 2,
        "reversed_line_pairs": sum(a > b for i, a in enumerate(ordered) for b in ordered[i + 1:]),
    }


def run_production_with_oracle(sample: AnnotatedPage) -> OCRResult:
    from PIL import Image
    from ..ocr import clean_page, detect_line_boxes, recognize_crops

    # POST /notes cleans the upload, then transcribe applies clean_page again.
    with Image.open(sample.page.image) as image:
        ready = clean_page(clean_page(image))
    labels = [line.box for line in sample.lines]
    width, height = ready.size
    for i, (_, _, right, bottom) in enumerate(labels, 1):
        if right > width or bottom > height:
            raise ValueError(f"Page {sample.page.id!r}, line {i}: box outside the oriented image")
    found = detect_line_boxes(ready)
    return OCRResult(found, recognize_crops(ready, found), recognize_crops(ready, labels))


def evaluate(
    samples: list[AnnotatedPage],
    run: Callable[[AnnotatedPage], OCRResult],
    threshold: float,
) -> dict:
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be greater than 0 and at most 1")
    if not samples:
        raise ValueError("No annotated pages")
    e2e_text, oracle_text, geometry = {}, {}, []
    for sample in samples:
        output = run(sample)
        if (len(output.detected_boxes) != len(output.detected_text) or
                len(sample.lines) != len(output.oracle_text)):
            raise ValueError(f"Page {sample.page.id!r}: recognizer must return one result per crop")
        e2e_text[sample.page.id] = "\n".join(output.detected_text)
        oracle_text[sample.page.id] = "\n".join(output.oracle_text)
        counts = line_counts(output.detected_boxes, [line.box for line in sample.lines], threshold)
        geometry.append({"id": sample.page.id, **counts})

    pages = [sample.page for sample in samples]
    totals = {k: sum(row[k] for row in geometry) for k in geometry[0] if k != "id"}

    def rate(num, den):
        return num / den if den else None

    return {
        "mode": "production_image_ocr_oracle",
        "end_to_end": build_report(pages, lambda p: e2e_text[p.id], mode="detected_crops"),
        "oracle_crops": build_report(pages, lambda p: oracle_text[p.id], mode="labeled_crops_in_labeled_order"),
        "geometry": {
            "iou_threshold": threshold,
            "precision": rate(totals["matched_lines"], totals["detected_lines"]),
            "recall": rate(totals["matched_lines"], totals["reference_lines"]),
            "matched_pair_inversion_rate": rate(totals["reversed_line_pairs"], totals["matched_line_pairs"]),
            "totals": totals,
            "page_results": geometry,
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with id, image, text, and lines")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        samples = load_annotated_pages(args.manifest)
        for sample in samples:
            if not sample.page.image.is_file():
                raise ValueError(f"Page {sample.page.id!r}: image not found: {sample.page.image}")
        report = evaluate(samples, run_production_with_oracle, args.iou_threshold)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
