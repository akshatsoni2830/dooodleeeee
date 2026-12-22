"""Shared setup for the API tests: synthetic files, throwaway databases and no OCR models.

Always import this as `api_fixture`, never through a test file. The app must be loaded once, with one stand-in
for ocr.py; a second copy would raise a ModelUnavailable that the app does not recognise.
"""
import io
import sqlite3
import sys
import tempfile
import types
import unittest
import zlib
from pathlib import Path

from PIL import Image, ImageDraw


class ModelUnavailable(RuntimeError):
    pass


# Stand in for ocr.py, which loads the real models. Recognition is not what is tested here.
sys.modules["ocr"] = types.SimpleNamespace(ModelUnavailable=ModelUnavailable, clean_page=lambda image: image.convert("L"), transcribe=None, transcribe_code=None, upright=lambda image: image)
import db  # noqa: E402

TEMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
db.DATABASE = Path(TEMP.name) / "unused" / "doooodle.db"  # before importing app, which opens the database
import app  # noqa: E402

LEGACY = """
CREATE TABLE notes (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, scan_date TEXT NOT NULL,
  subject TEXT NOT NULL DEFAULT '', topic TEXT NOT NULL DEFAULT '',
  image_path TEXT NOT NULL, canvas_x REAL NOT NULL DEFAULT 80,
  canvas_y REAL NOT NULL DEFAULT 80, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE blocks (
  id INTEGER PRIMARY KEY, note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
  content TEXT NOT NULL, block_order INTEGER NOT NULL
);
INSERT INTO notes(id, title, scan_date, image_path) VALUES (7, 'Old synthetic note', '2026-01-02', 'old.png');
INSERT INTO blocks(id, note_id, content, block_order) VALUES (9, 7, 'old corrected line', 0);
"""


def fresh(legacy_sql=""):
    folder = Path(tempfile.mkdtemp(dir=TEMP.name))
    db.DATABASE, app.UPLOADS, app.ORIGINALS = folder / "doooodle.db", folder / "uploads", folder / "originals"
    app.UPLOADS.mkdir()
    app.transcribe = lambda image: ["a synthetic line"]
    app.transcribe_code = lambda image: ["<p>synthetic</p>"]
    if legacy_sql:
        sqlite3.connect(db.DATABASE).executescript(legacy_sql)
    db.init_db()
    return app.app.test_client()


def files():
    return [path for folder in (app.ORIGINALS, app.UPLOADS) if folder.exists() for path in folder.iterdir()]


def rows(sql):
    with db.connect() as connection:
        return [tuple(row) for row in connection.execute(sql)]


def send(client, data, name):
    return client.post("/notes", data={"scan": (io.BytesIO(data), name)})


def photo(kind="JPEG"):
    image = Image.new("RGB", (120, 60), "white")
    ImageDraw.Draw(image).line((10, 10, 100, 50), fill="blue", width=4)
    exif = Image.Exif()
    exif[0x010E] = "synthetic description"
    out = io.BytesIO()
    image.save(out, kind, exif=exif)
    return out.getvalue()


def pdf(*pages):
    """Hand-made PDF. Pages are 'ok', 'blank' (valid, nothing on it), 'missing' (points at no object, so pdfium
    raises) or 'garbled' (drawing data that cannot be decoded, which pdfium shows as white without raising)."""
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>"}
    for index, kind in enumerate(pages):
        page, drawing = 3 + 2 * index, {"ok": zlib.compress(b"0 0 0 rg 20 40 100 20 re f"), "blank": zlib.compress(b"")}.get(kind, b"\x00garbage")
        if kind != "missing":
            objects[page] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents %d 0 R >>" % (page + 1)
            objects[page + 1] = b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(drawing), drawing)
    objects[2] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(pages), b" ".join(b"%d 0 R" % (3 + 2 * i) for i in range(len(pages))))
    out, size, table = b"%PDF-1.4\n", 3 + 2 * len(pages), b"0000000000 65535 f \n"
    for number in range(1, size):
        table += b"%010d 00000 n \n" % len(out) if number in objects else b"0000000000 65535 f \n"
        if number in objects:
            out += b"%d 0 obj\n%s\nendobj\n" % (number, objects[number])
    return out + b"xref\n0 %d\n%strailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (size, table, size, len(out))


def function_tests(namespace):
    """Let unittest run a file's plain test_ functions. Without this it skips them and still reports OK."""
    def load_tests(loader, tests, pattern):
        tests.addTests(unittest.FunctionTestCase(check, description=name) for name, check in list(namespace.items()) if name.startswith("test_"))
        return tests
    return load_tests
