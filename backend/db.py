import sqlite3
from pathlib import Path

DATABASE = Path(__file__).parent / "data" / "doooodle.db"


def connect():
    DATABASE.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS notes (
          id INTEGER PRIMARY KEY, title TEXT NOT NULL, scan_date TEXT NOT NULL,
          subject TEXT NOT NULL DEFAULT '', topic TEXT NOT NULL DEFAULT '',
          image_path TEXT NOT NULL, canvas_x REAL NOT NULL DEFAULT 80,
          canvas_y REAL NOT NULL DEFAULT 80, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS blocks (
          id INTEGER PRIMARY KEY, note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
          content TEXT NOT NULL, block_order INTEGER NOT NULL
        );
        -- One row per upload. The untouched file is data/originals/<id>.
        CREATE TABLE IF NOT EXISTS imports (
          id TEXT PRIMARY KEY, filename TEXT NOT NULL, mimetype TEXT NOT NULL,
          sha256 TEXT NOT NULL, size INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        -- One row per page of an upload: note_id when it was imported, error when it was not.
        -- blank marks an imported page of one flat colour: really empty, or damaged without pdfium noticing.
        CREATE TABLE IF NOT EXISTS import_pages (
          import_id TEXT NOT NULL REFERENCES imports(id), page_number INTEGER NOT NULL,
          note_id INTEGER UNIQUE REFERENCES notes(id), error TEXT, blank INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY (import_id, page_number)
        );
        """)
