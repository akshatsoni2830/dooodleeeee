"""Import checks on synthetic files and throwaway databases. Run: python backend/test_imports.py"""
import hashlib
import io
import sqlite3
import sys
import tempfile
import types
import zlib
from pathlib import Path

from PIL import Image, ImageDraw


class ModelUnavailable(RuntimeError):
    pass


# Stand in for ocr.py, which loads the real models. Recognition is not what is tested here.
sys.modules["ocr"] = types.SimpleNamespace(ModelUnavailable=ModelUnavailable, clean_page=lambda image: image.convert("L"), transcribe=None)
sys.path.insert(0, str(Path(__file__).parent))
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


def assert_nothing_kept():
    assert files() == [], files()
    assert [rows(f"SELECT count(*) FROM {table}") for table in ("notes", "blocks", "imports", "import_pages")] == [[(0,)]] * 4


def test_original_image_bytes_are_kept_once_and_stay_private():
    for name, data in (("photo.jpg", photo() + b"bytes after the image"), ("scan.png", photo("PNG"))):
        client = fresh()
        response = send(client, data, name)
        assert response.status_code == 201, response.data
        [original] = app.ORIGINALS.iterdir()
        [preview] = app.UPLOADS.iterdir()
        assert original.read_bytes() == data
        assert preview.read_bytes() != data
        assert rows("SELECT id, filename, sha256, size FROM imports") == [(original.name, name, hashlib.sha256(data).hexdigest(), len(data))]
        [note] = response.get_json()
        assert note["source"] == {"page_number": 1, "page_count": 1, "failed_pages": [], "blank_pages": []}
        assert original.name not in response.get_data(as_text=True) + client.get("/notes").get_data(as_text=True), "the storage id must stay private"
        for path in (original.name, f"../originals/{original.name}", f"..%2foriginals%2f{original.name}", f"..%5coriginals%5c{original.name}"):
            assert client.get(f"/uploads/{path}").status_code == 404, path


def test_partial_pdf_keeps_good_pages_and_names_the_bad_ones():
    client, data = fresh(), pdf("ok", "missing", "ok")
    response = send(client, data, "pages.pdf")
    assert response.status_code == 201, response.data
    assert client.get("/notes").get_json()[::-1] == response.get_json(), "the failures must still be reported after a reload"
    notes = response.get_json()
    assert [note["source"]["page_number"] for note in notes] == [1, 3]
    for note in notes:
        assert note["source"]["page_count"] == 3
        assert [page["page_number"] for page in note["source"]["failed_pages"]] == [2]
        assert all(page["error"] for page in note["source"]["failed_pages"])
        assert note["source"]["blank_pages"] == []
        assert client.get(f"/uploads/{note['image_path']}").status_code == 200
    [original] = app.ORIGINALS.iterdir()
    assert original.read_bytes() == data
    assert len(list(app.UPLOADS.iterdir())) == 2


def test_blank_pages_are_kept_and_labelled_not_failed():
    # A separator or the back of a scan. White alone does not prove damage, so nothing is dropped.
    for kinds, failed, blank in (
        (("ok", "blank", "ok"), [], [2]),
        (("blank",), [], [1]),
        (("ok", "blank", "missing", "garbled", "ok"), [3], [2, 4]),  # pdfium cannot tell 'garbled' from 'blank'
    ):
        client = fresh()
        app.transcribe = lambda image: [] if image.getextrema() == (255, 255) else ["a synthetic line"]
        response = send(client, pdf(*kinds), "pages.pdf")
        assert response.status_code == 201, (kinds, response.data)
        notes = response.get_json()
        assert [note["source"]["page_number"] for note in notes] == [n for n in range(1, len(kinds) + 1) if n not in failed]
        assert len(list(app.UPLOADS.iterdir())) == len(notes)
        for note in notes:
            assert [page["page_number"] for page in note["source"]["failed_pages"]] == failed
            assert note["source"]["blank_pages"] == blank
            assert (note["blocks"] == []) == (note["source"]["page_number"] in blank)


def test_total_failure_is_explicit_and_leaves_nothing_behind():
    def crash(image):
        raise ValueError("synthetic crash")

    def unavailable(image):
        raise ModelUnavailable("The model is unavailable.")

    for data, name, transcribe, status, pages in (
        (b"hello", "note.txt", None, 400, [1]),
        (photo("PNG")[:200], "cut-off.png", None, 400, [1]),
        (pdf("ok", "ok")[:150], "cut-off.pdf", None, 400, []),
        (pdf("missing", "missing"), "broken.pdf", None, 400, [1, 2]),
        (photo(), "photo.jpg", crash, 500, [1]),
        (pdf("ok", "ok"), "pages.pdf", crash, 500, [1, 2]),
        (pdf("ok", "ok"), "pages.pdf", unavailable, 503, [1, 2]),
    ):
        client = fresh()
        app.transcribe = transcribe or app.transcribe
        response = send(client, data, name)
        assert response.status_code == status, (name, response.status_code, response.data)
        assert "Nothing was imported" in response.get_json()["error"], response.data
        assert [page["page_number"] for page in response.get_json()["failed_pages"]] == pages
        assert_nothing_kept()


def test_losing_the_model_halfway_reports_every_remaining_page():
    client, calls = fresh(), []

    def transcribe(image):
        calls.append(1)
        if len(calls) > 1:
            raise ModelUnavailable("The model is unavailable.")
        return ["a synthetic line"]

    app.transcribe = transcribe
    [note] = send(client, pdf("ok", "ok", "ok", "ok"), "pages.pdf").get_json()
    assert [page["page_number"] for page in note["source"]["failed_pages"]] == [2, 3, 4]
    assert len(calls) == 2, "loading the model again for every page would be slow and pointless"
    assert len(files()) == 2


def test_failed_writes_leave_nothing_behind():
    client = fresh()
    with db.connect() as connection:
        connection.execute("CREATE TRIGGER full BEFORE INSERT ON import_pages WHEN NEW.page_number = 2 BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END")
    assert send(client, pdf("ok", "ok"), "pages.pdf").status_code == 500
    assert_nothing_kept()


def test_legacy_database_is_only_added_to():
    client = fresh(LEGACY)
    old = "SELECT name, sql FROM sqlite_master WHERE tbl_name IN ('notes', 'blocks') ORDER BY name"
    untouched = sqlite3.connect(":memory:")
    untouched.executescript(LEGACY)
    db.init_db()  # starting again must be harmless
    assert rows(old) == untouched.execute(old).fetchall()
    assert rows("SELECT id, title, scan_date, image_path FROM notes") == [(7, "Old synthetic note", "2026-01-02", "old.png")]
    assert rows("SELECT * FROM blocks") == [(9, 7, "old corrected line", 0)]

    [note] = client.get("/notes").get_json()
    assert note["source"] is None and note["blocks"][0]["content"] == "old corrected line"
    assert client.patch("/notes/7", json={"title": "Renamed"}).get_json()["source"] is None
    assert client.patch("/blocks/9", json={"content": "edited"}).status_code == 200
    assert send(client, photo(), "photo.jpg").status_code == 201
    assert [note["title"] for note in client.get("/notes").get_json()] == ["a synthetic line", "Renamed"]


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok", name)
