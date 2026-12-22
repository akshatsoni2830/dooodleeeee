from __future__ import annotations

import hashlib
import io
import os
from datetime import date
from pathlib import Path
from uuid import uuid4

import pypdfium2 as pdfium
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image

try:
    from .db import connect, init_db
    from .ocr import ModelUnavailable, clean_page, transcribe, transcribe_code, upright
except ImportError:  # Supports `python backend/app.py` as well as module imports.
    from db import connect, init_db
    from ocr import ModelUnavailable, clean_page, transcribe, transcribe_code, upright

ROOT = Path(__file__).parent
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)
ORIGINALS = ROOT / "data" / "originals"  # private: no route serves this folder, /uploads only has the previews
app = Flask(__name__)
DEFAULT_FRONTEND_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")
FRONTEND_ORIGINS = DEFAULT_FRONTEND_ORIGINS + tuple(
    origin.strip() for origin in os.environ.get("DOOOODLE_EXTRA_FRONTEND_ORIGINS", "").split(",")
    if origin.strip() and origin.strip() not in {"*", "null"}
)
CORS(app, origins=FRONTEND_ORIGINS)
init_db()


@app.before_request
def reject_untrusted_browser_origin():
    # Deny the request itself, not just access to its response. Browsers can send
    # simple cross-origin POSTs without a preflight. Local CLI clients omit Origin.
    if request.host.partition(":")[0].lower() not in {"localhost", "127.0.0.1"}:
        return jsonify(error="Only a local API host is allowed."), 403
    origin = request.headers.get("Origin")
    if origin is not None and origin not in FRONTEND_ORIGINS:
        return jsonify(error="Browser origin is not allowed."), 403



def load_page(data, doc, index):
    """Return one page as an image, or raise if it cannot be read. doc is None for an image upload."""
    if doc is None:
        return Image.open(io.BytesIO(data))
    return doc[index].render(scale=200 / 72).to_pil()


def note_row(row):
    note = dict(row)
    with connect() as db:
        note["blocks"] = [dict(block) for block in db.execute("SELECT id, content, block_order FROM blocks WHERE note_id=? ORDER BY block_order", (note["id"],))]
        page = db.execute("SELECT import_id, page_number FROM import_pages WHERE note_id=?", (note["id"],)).fetchone()
        pages = db.execute("SELECT page_number, error, blank FROM import_pages WHERE import_id=? ORDER BY page_number", (page["import_id"],)).fetchall() if page else []
    # None for notes made before originals were kept
    note["source"] = {
        "page_number": page["page_number"], "page_count": len(pages),
        "failed_pages": [{"page_number": item["page_number"], "error": item["error"]} for item in pages if item["error"]],
        "blank_pages": [item["page_number"] for item in pages if item["blank"]],
    } if page else None
    return note


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/notes")
def notes():
    subject, topic, scan_date = request.args.get("subject", ""), request.args.get("topic", ""), request.args.get("scan_date", "")
    query = "SELECT * FROM notes WHERE subject LIKE ? AND topic LIKE ? AND scan_date LIKE ? ORDER BY scan_date DESC, id DESC"
    with connect() as db:
        rows = db.execute(query, (f"%{subject}%", f"%{topic}%", f"%{scan_date}%")).fetchall()
    return jsonify([note_row(row) for row in rows])


@app.post("/notes")
def create_note():
    upload = request.files.get("scan")
    if not upload or not upload.filename:
        return {"error": "Attach a scan image or PDF."}, 400
    mode = request.form.get("mode") or "text"
    if mode not in ("text", "code"):
        return {"error": "Nothing was imported. This reading mode is not supported.", "failed_pages": []}, 400
    title = request.form.get("title")
    scan_date = request.form.get("scan_date") or date.today().isoformat()
    subject, topic = request.form.get("subject", ""), request.form.get("topic", "")
    data, import_id = upload.read(), uuid4().hex
    is_pdf = upload.filename.lower().endswith(".pdf") or upload.mimetype == "application/pdf"
    try:
        doc = pdfium.PdfDocument(data) if is_pdf else None
    except pdfium.PdfiumError:
        return {"error": "Nothing was imported. This PDF could not be opened.", "failed_pages": []}, 400

    original = ORIGINALS / import_id
    written, kept = {original}, set()  # whatever is written but not kept by the end is deleted
    pages, status, unavailable = [], 400, None
    try:
        ORIGINALS.mkdir(parents=True, exist_ok=True)
        original.write_bytes(data)
        for number in range(1, (len(doc) if is_pdf else 1) + 1):
            page = {"page_number": number, "error": unavailable, "blank": False}
            pages.append(page)
            if unavailable:
                continue  # the model will not load for the remaining pages either
            error, code = "The page is damaged or not a supported file.", 400
            try:
                image = load_page(data, doc, number - 1)
                darkest, lightest = image.convert("L").getextrema()
                # Kept but labelled: this may be a separator page, or damage that pdfium drew as white without an error.
                page["blank"] = darkest == lightest
                error, code = "Text recognition failed.", 500
                photo = upright(image)  # turns only the preview and what is read, never the stored original
                image = clean_page(photo)
                lines = transcribe_code(photo) if mode == "code" else transcribe(image)
                error, code = "The page preview could not be saved.", 500
                preview = UPLOADS / f"{uuid4().hex}.png"
                written.add(preview)
                image.save(preview)
                page.update(lines=lines, preview=preview)
            except ModelUnavailable as exc:
                page["error"], status = str(exc), 503
                unavailable = page["error"]
            except Exception:  # one bad page must not cost the good ones
                app.logger.exception("Page %s: %s", number, error)
                page["error"], status = error, max(status, code)

        failed = [{"page_number": page["page_number"], "error": page["error"]} for page in pages if page["error"]]
        if len(failed) == len(pages):
            reasons = " ".join(dict.fromkeys(page["error"] for page in failed)) or "The file has no pages."
            return {"error": f"Nothing was imported. {reasons}", "failed_pages": failed}, status

        created_ids = []
        with connect() as db:
            db.execute("INSERT INTO imports(id, filename, mimetype, sha256, size) VALUES(?,?,?,?,?)", (import_id, upload.filename, upload.mimetype, hashlib.sha256(data).hexdigest(), len(data)))
            for page in pages:
                note_id = None
                if not page["error"]:
                    lines = page["lines"]
                    page_title = title or next((line[:60] for line in lines if line), "Untitled note")
                    offset = (page["page_number"] - 1) * 40  # stagger multi-page PDFs so pages don't stack exactly on top of each other
                    note_id = db.execute("INSERT INTO notes(title, scan_date, subject, topic, image_path, canvas_x, canvas_y) VALUES(?,?,?,?,?,?,?)", (page_title, scan_date, subject, topic, page["preview"].name, 80 + offset, 80 + offset)).lastrowid
                    db.executemany("INSERT INTO blocks(note_id, content, block_order) VALUES(?,?,?)", [(note_id, line, index) for index, line in enumerate(lines)])
                    created_ids.append(note_id)
                db.execute("INSERT INTO import_pages(import_id, page_number, note_id, error, blank) VALUES(?,?,?,?,?)", (import_id, page["page_number"], note_id, page["error"], page["blank"] and not page["error"]))
        kept = {original, *(page["preview"] for page in pages if not page["error"])}
    finally:
        if is_pdf:
            doc.close()
        for path in written - kept:
            path.unlink(missing_ok=True)
    with connect() as db:
        rows = [db.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone() for note_id in created_ids]
    reader = {"reader": "code"} if mode == "code" else {}  # lets the page tell that Code was really used
    return jsonify([{**note_row(row), **reader} for row in rows]), 201


@app.patch("/notes/<int:note_id>")
def update_note(note_id):
    payload = request.get_json() or {}
    allowed = {key: payload[key] for key in ("title", "scan_date", "subject", "topic", "canvas_x", "canvas_y") if key in payload}
    if not allowed:
        return {"error": "No editable fields supplied."}, 400
    sets = ", ".join(f"{key}=?" for key in allowed)
    with connect() as db:
        db.execute(f"UPDATE notes SET {sets} WHERE id=?", (*allowed.values(), note_id))
        row = db.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
    return jsonify(note_row(row)) if row else ({"error": "Note not found."}, 404)


@app.patch("/blocks/<int:block_id>")
def update_block(block_id):
    content = (request.get_json() or {}).get("content", "")
    if not content.strip():
        return {"error": "Text cannot be empty."}, 400
    with connect() as db:
        db.execute("UPDATE blocks SET content=? WHERE id=?", (content, block_id))  # kept as typed: indentation can matter
    return {"ok": True}


@app.put("/notes/<int:note_id>/blocks/<int:block_id>")
def put_block(note_id, block_id):
    """Add a line before another one, or at the end. The caller picks the id, so a retry cannot add the line twice."""
    payload = request.get_json() or {}
    content, before = payload.get("content"), payload.get("before")
    if not isinstance(content, str) or not content.strip():
        return {"error": "Text cannot be empty."}, 400
    if not 0 < block_id < 2**53:  # larger numbers are not exact in JavaScript
        return {"error": "Invalid line id."}, 400
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")  # read the order and change it as one step
        note = db.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
        if not note:
            return {"error": "Note not found."}, 404
        existing = db.execute("SELECT note_id FROM blocks WHERE id=?", (block_id,)).fetchone()
        if existing and existing["note_id"] != note_id:
            return {"error": "This line id belongs to another note."}, 409
        if existing:  # a retry whose first answer was lost: keep its place, take the latest text
            db.execute("UPDATE blocks SET content=? WHERE id=?", (content, block_id))
        else:
            order = [row["id"] for row in db.execute("SELECT id FROM blocks WHERE note_id=? ORDER BY block_order, id", (note_id,))]
            if before is not None and before not in order:
                return {"error": "The line next to this one is gone. Reload the page to see the current note."}, 409
            order.insert(len(order) if before is None else order.index(before), block_id)
            db.execute("INSERT INTO blocks(id, note_id, content, block_order) VALUES(?,?,?,?)", (block_id, note_id, content, len(order)))
            db.executemany("UPDATE blocks SET block_order=? WHERE id=?", [(index, line_id) for index, line_id in enumerate(order)])
    return jsonify(note_row(note))


@app.get("/uploads/<path:filename>")
def uploads(filename):
    return send_from_directory(UPLOADS, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
