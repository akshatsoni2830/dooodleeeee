"""Measure the production OCR pipeline on labeled, full-page images."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath
from typing import Callable, Iterable, Sequence
import unicodedata


@dataclass(frozen=True)
class Page:
    id: str
    image: Path
    text: str


def read_records(path: Path) -> Iterable[tuple[str, dict]]:
    """Read strict JSONL; don't silently skip mislabeled or duplicate samples."""
    ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            page_id = row.get("id")
            if not isinstance(page_id, str) or not page_id.strip() or page_id != page_id.strip():
                raise ValueError(f"{path}:{number}: expected a nonempty id without edge whitespace")
            if page_id in ids:
                raise ValueError(f"{path}:{number}: duplicate id {page_id!r}")
            ids.add(page_id)
            yield page_id, row
    if not ids:
        raise ValueError(f"{path}: no records")


def parse_page(page_id: str, row: dict, base: Path) -> Page:
    image, text = row.get("image"), row.get("text")
    if not isinstance(image, str) or not image.strip() or not isinstance(text, str):
        raise ValueError(f"Page {page_id!r}: expected image path and string text")
    image_path = Path(image)
    if (image_path.anchor or PureWindowsPath(image).anchor) or image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError(f"Page {page_id!r}: expected a relative .png, .jpg, .jpeg or .webp image")
    return Page(page_id, base / image_path, text)


def load_pages(manifest: Path) -> list[Page]:
    return [parse_page(page_id, row, manifest.parent) for page_id, row in read_records(manifest)]


def load_predictions(predictions: Path, page_ids: set[str]) -> dict[str, str]:
    by_id = {}
    for page_id, row in read_records(predictions):
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Prediction {page_id!r}: expected string text")
        by_id[page_id] = text
    if by_id.keys() != page_ids:
        missing = sorted(page_ids - by_id.keys())
        unexpected = sorted(by_id.keys() - page_ids)
        raise ValueError(f"Prediction IDs must match manifest exactly; missing={missing}, unexpected={unexpected}")
    return by_id


def normalize(text: str) -> str:
    # Treat line breaks like other whitespace; keep case, punctuation and order.
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def build_report(pages: list[Page], predict: Callable[[Page], str], *, mode: str) -> dict:
    results = []
    for page in pages:
        reference = normalize(page.text)
        predicted = normalize(predict(page))
        reference_words, predicted_words = reference.split(), predicted.split()
        results.append({
            "id": page.id,
            "reference_characters": len(reference),
            "character_edits": edit_distance(reference, predicted),
            "reference_words": len(reference_words),
            "word_edits": edit_distance(reference_words, predicted_words),
            "blank_reference": not reference,
            "blank_prediction": not predicted,
        })
    totals = {key: sum(row[key] for row in results) for key in (
        "reference_characters", "character_edits", "reference_words", "word_edits"
    )}
    return {
        "mode": mode,
        "pages": len(results),
        "normalization": "Unicode NFC; collapse whitespace; preserve case, punctuation and order",
        "cer": totals["character_edits"] / totals["reference_characters"] if totals["reference_characters"] else None,
        "wer": totals["word_edits"] / totals["reference_words"] if totals["reference_words"] else None,
        "totals": totals,
        "page_results": results,
    }


def predict_with_production_ocr(page: Page) -> str:
    from PIL import Image
    from ..ocr import clean_page, transcribe, upright

    # Match the image branch of POST /notes: turn the uploaded scan upright, clean it,
    # then pass it through transcribe (which currently cleans it again).
    with Image.open(page.image) as image:
        return "\n".join(transcribe(clean_page(upright(image))))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with id, image and text")
    parser.add_argument(
        "--predictions", type=Path,
        help="Score supplied JSONL (id and text) without images or OCR dependencies",
    )
    args = parser.parse_args(argv)
    try:
        pages = load_pages(args.manifest)
        if args.predictions:
            predictions = load_predictions(args.predictions, {page.id for page in pages})
            report = build_report(pages, lambda page: predictions[page.id], mode="supplied_predictions")
        else:
            for page in pages:
                if not page.image.is_file():
                    raise ValueError(f"Page {page.id!r}: image not found: {page.image}")
            report = build_report(pages, predict_with_production_ocr, mode="production_image_ocr")
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
