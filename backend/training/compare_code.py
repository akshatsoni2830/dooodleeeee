"""Compare two readers on whole pages with text typed by a person. Offline; prints totals only.

Put each photo next to a UTF-8 text file with the same name (page1.jpg, page1.txt) in a private folder outside
any Git repository. Type the text from the photo, never from OCR output. Nothing is written or uploaded, and
no text or file name is printed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from typing import Callable, Sequence

PHOTOS = {".jpg", ".jpeg", ".png"}
SYMBOLS = {"brackets": "()[]{}<>", "quotes": "'\""}


def align(truth: Sequence, read: Sequence, cost: Callable) -> list[tuple[int | None, int | None]]:
    """Cheapest in-order pairing. cost(a, b) may be None to forbid a pair; cost(a, None) is the price of a gap."""
    rows, columns = len(truth), len(read)
    best = [[0.0] * (columns + 1) for _ in range(rows + 1)]
    step = [[""] * (columns + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        for j in range(columns + 1):
            options = [(0.0, "")] if i == j == 0 else []
            if i and j and (price := cost(truth[i - 1], read[j - 1])) is not None:
                options.append((best[i - 1][j - 1] + price, "pair"))
            if i:
                options.append((best[i - 1][j] + cost(truth[i - 1], None), "missed"))
            if j:
                options.append((best[i][j - 1] + cost(read[j - 1], None), "extra"))
            best[i][j], step[i][j] = min(options, key=lambda option: option[0])
    pairs, i, j = [], rows, columns
    while i or j:
        move = step[i][j]
        i, j = i - (move != "extra"), j - (move != "missed")
        pairs.append((None if move == "extra" else i, None if move == "missed" else j))
    return pairs[::-1]


def characters(a: str, b: str | None) -> float:
    return 1 if b is None else float(a != b)


def edits(truth: str, read: str) -> int:
    return sum(i is None or j is None or truth[i] != read[j] for i, j in align(truth, read, characters))


def lines_cost(a: str, b: str | None) -> float | None:
    if b is None:
        return len(a)
    distance = edits(a, b)
    return distance if distance <= 0.6 * max(len(a), len(b)) else None  # too different to be the same line


def score(truth: str, read: list[str]) -> Counter:
    """Spaces are ignored except for exact lines, because line crops do not keep indentation."""
    expected = [line.strip() for line in truth.splitlines() if line.strip()]
    kept = [line.strip() for line in read if line.strip()]
    a, b = (["".join(line.split()) for line in lines] for lines in (expected, kept))
    total = Counter(pages=1, lines=len(a), characters=sum(map(len, a)), character_edits=edits("".join(a), "".join(b)),
                    empty_lines=len(read) - len(kept))
    for i, j in align(a, b, lines_cost):
        total["missed_lines"] += j is None
        total["extra_lines"] += i is None
        total["exact_lines"] += i is not None and j is not None and expected[i] == kept[j]
        left, right = a[i] if i is not None else "", b[j] if j is not None else ""
        for m, n in align(left, right, characters):
            same = m is not None and n is not None and left[m] == right[n]
            for name, symbols in SYMBOLS.items():
                total[f"{name}_matched"] += same and left[m] in symbols
                total[f"{name}_missed"] += not same and m is not None and left[m] in symbols
                total[f"{name}_invented"] += not same and n is not None and right[n] in symbols
    return total


def compare(pages: list[tuple[Path, str]], readers: dict[str, Callable]) -> dict:
    from PIL import Image

    results = {name: [] for name in readers}
    for photo, truth in pages:
        for name, reader in readers.items():
            with Image.open(photo) as image:
                results[name].append(score(truth, reader(image)))
    report = {}
    for name, scores in results.items():
        total = sum(scores, Counter())
        total["character_error"] = round(total["character_edits"] / total["characters"], 4) if total["characters"] else None
        report[name] = {key: total[key] for key in ("character_error", *(k for k in scores[0]))} if scores else {}
    a, b = ([row["character_edits"] for row in scores] for scores in results.values())
    report["second_reader"] = {"better_pages": sum(y < x for x, y in zip(a, b)), "worse_pages": sum(y > x for x, y in zip(a, b)), "same_pages": sum(x == y for x, y in zip(a, b))}
    return report


def load(folder: Path) -> list[tuple[Path, str]]:
    if any((parent / ".git").exists() for parent in (folder, *folder.parents)):
        raise ValueError("This folder is inside a Git repository. Move the pages somewhere private outside it.")
    photos = sorted(path for path in folder.iterdir() if path.suffix.lower() in PHOTOS)
    names = [path.stem.casefold() for path in photos]
    texts = {path.stem.casefold(): path for path in folder.iterdir() if path.suffix.lower() == ".txt"}
    if not photos or len(set(names)) != len(names) or set(names) != set(texts):
        raise ValueError(f"Every photo needs exactly one text file with the same name: {len(photos)} photos, {len(texts)} text files, "
                         f"{len(set(names) ^ set(texts))} without a partner.")
    pages = []
    for photo in photos:
        try:
            text = texts[photo.stem.casefold()].read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("A text file is not saved as UTF-8.") from None
        if not text.strip():
            raise ValueError("A text file is empty. Leave out pages without text.")
        pages.append((photo, text))
    return pages


def available_readers() -> dict[str, Callable]:
    from .. import ocr

    # The same steps as POST /notes. code-before is Code reading before it used the untouched photo.
    return {
        "notes": lambda image: ocr.transcribe(ocr.clean_page(ocr.upright(image))),
        "code-before": lambda image: ocr.transcribe_code(ocr.upright(image), boosted=True),
        "code": lambda image: ocr.transcribe_code(ocr.upright(image)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--readers", nargs=2, default=["code-before", "code"], metavar=("FIRST", "SECOND"))
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        pages = load(args.folder.resolve())
        readers = available_readers()
        if len(set(args.readers)) != 2 or not set(args.readers) <= set(readers):
            raise ValueError(f"Choose two different readers from: {', '.join(readers)}")
        report = compare(pages, {name: readers[name] for name in args.readers})
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
