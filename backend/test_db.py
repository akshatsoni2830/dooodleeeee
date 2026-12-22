import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from api_fixture import db, function_tests  # noqa: E402


def test_database_creates_note_and_blocks():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        db.DATABASE = Path(folder) / "doooodle.db"  # never the real one
        db.init_db()
        with db.connect() as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"notes", "blocks", "imports", "import_pages"} <= tables


load_tests = function_tests(globals())

if __name__ == "__main__":
    unittest.main()
