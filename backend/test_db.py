import tempfile
from pathlib import Path

try:
    from . import db
except ImportError:
    import db


def test_database_creates_note_and_blocks():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        db.DATABASE = Path(folder) / "doooodle.db"  # never the real one
        db.init_db()
        with db.connect() as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"notes", "blocks", "imports", "import_pages"} <= tables


if __name__ == "__main__":
    test_database_creates_note_and_blocks()
    print("database check passed")
