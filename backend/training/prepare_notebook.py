"""Check private notebook photos and hand-typed text, then write a manifest for evaluate_pages.

Put each photo next to a text file with the same name (page1.jpg, page1.txt) in one folder outside
any Git repository. This runs offline. It never runs OCR and writes only manifest.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from typing import Sequence
import unicodedata

from .evaluate_pages import parse_page

PHOTOS = {".jpg", ".jpeg", ".png"}
MANIFEST = "manifest.jsonl"
IGNORED = {MANIFEST, "desktop.ini", "thumbs.db"}
BLANK = "[blank]"


def page_key(name: str) -> str:
    """page1.jpg, Page1.TXT and page1.txt.txt (Windows hides the last ending) are all the same page."""
    path = Path(name)
    while path.suffix.lower() in PHOTOS | {".txt"}:
        path = path.with_suffix("")
    return unicodedata.normalize("NFC", path.name).casefold()


def read_text(path: Path) -> str:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("not saved as UTF-8. In Notepad choose File > Save as > Encoding: UTF-8") from None
    if "\x00" in text or "\ufffd" in text:
        raise ValueError("contains damaged characters. Retype them and save as UTF-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError(f"empty. Type the page's text, or only {BLANK} if the page really is blank")
    return "" if text.casefold() == BLANK else text


def read_photo(path: Path) -> bytes:
    from PIL import Image

    data = path.read_bytes()
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            kind = image.format
    except Exception:  # Pillow raises many types for damaged files
        kind = None
    if kind not in {"JPEG", "MPO", "PNG"}:  # MPO is what many phones save as .jpg
        raise ValueError("not a readable JPG or PNG. Export the photo again as JPG or PNG")
    return data


def check(folder: Path) -> tuple[list[dict], list[str]]:
    """Return manifest rows and every problem found, without changing the folder."""
    photos: dict[str, list[Path]] = {}
    texts: dict[str, list[Path]] = {}
    rows, problems, seen = [], [], {}
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        if path.is_dir():
            problems.append(f"{path.name}: subfolders are not read. Put every photo and text file in one folder")
        elif suffix in PHOTOS:
            photos.setdefault(page_key(path.name), []).append(path)
        elif suffix == ".txt":
            texts.setdefault(page_key(path.name), []).append(path)
        elif suffix != ".json" and path.name.casefold() not in IGNORED and not path.name.startswith("."):
            problems.append(f"{path.name}: not a JPG, PNG or TXT file. Export photos as JPG or PNG, and move other files away")
    if not photos:
        problems.append("no photos found")
    for key in sorted(photos.keys() | texts.keys()):
        page_photos, page_texts = photos.get(key, []), texts.get(key, [])
        if not page_texts:
            problems.append(f"{', '.join(path.name for path in page_photos)}: no text file with the same name. Type what the page says by hand")
        elif not page_photos:
            problems.append(f"{', '.join(path.name for path in page_texts)}: no photo with the same name")
        elif len(page_photos) > 1 or len(page_texts) > 1:
            problems.append(f"{', '.join(sorted(path.name for path in page_photos + page_texts))}: these share one name. Keep one photo and one text file per page")
        else:
            [image], [sidecar] = page_photos, page_texts
            current = image
            try:
                digest = hashlib.sha256(read_photo(image)).hexdigest()
                if digest in seen:
                    raise ValueError(f"the same photo as {seen[digest]}")
                seen[digest] = image.name
                current = sidecar
                # Reports show ids, so use the photo's fingerprint instead of a file name that may contain a name.
                row = {"id": f"page-{digest[:16]}", "image": image.name, "text": read_text(sidecar)}
                current = image
                parse_page(row["id"], row, folder)
                rows.append(row)
            except (OSError, ValueError) as exc:
                problems.append(f"{current.name}: {exc}")
    return rows, problems


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder holding the photos and their text files")
    args = parser.parse_args(argv)
    # PowerShell passes "C:\My notes\" with the closing quote still attached.
    folder = Path(args.folder.rstrip('"')).expanduser().resolve()
    if not folder.is_dir():
        parser.exit(2, f"Folder not found: {folder}\n")
    repository = next((parent for parent in (folder, *folder.parents) if (parent / ".git").exists()), None)
    if repository:
        parser.exit(2, f"This folder is inside the Git repository {repository}. Move your notes somewhere private outside it.\n")
    synced = os.environ.get("OneDrive")
    if synced and folder.is_relative_to(Path(synced).resolve()):
        print("Warning: this folder is in OneDrive, which uploads your notes. Use a folder that is not synced to keep them on this PC.", file=sys.stderr)
    rows, problems = check(folder)
    manifest = folder / MANIFEST
    if problems:
        print("\n".join(problems), file=sys.stderr)
        stale = f" The existing {MANIFEST} is out of date." if manifest.exists() else ""
        parser.exit(2, f"\n{len(problems)} problem{'s' if len(problems) > 1 else ''} to fix. No manifest was written.{stale}\n")
    data = "".join(json.dumps(row) + "\n" for row in rows).encode("ascii")
    manifest.write_bytes(data)
    blank = sum(not row["text"] for row in rows)
    print(f"{len(rows)} page{'s' if len(rows) > 1 else ''} ready ({blank} blank). Wrote {MANIFEST} next to your photos.")
    print(f"Dataset version: {hashlib.sha256(data).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
