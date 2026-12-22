"""Checks for adding a line by hand, on throwaway databases. Run: python backend/test_add_line.py"""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from api_fixture import LEGACY, app, db, fresh, function_tests, pdf, rows, send  # noqa: E402

HTML = '\t  <li class="a">Tom &amp; "Jerry" \u2014 5 < 6, it\'s  OK</li>  \n    </ul> '
NEW = 2**40


def note(*lines):
    """A fresh database with one other note and one note holding these lines."""
    client = fresh()
    with db.connect() as connection:
        connection.execute("INSERT INTO notes(id, title, scan_date, image_path) VALUES (1, 'Other', '2026-01-02', 'other.png'), (2, 'Synthetic', '2026-01-02', 'scan.png')")
        connection.execute("INSERT INTO blocks(id, note_id, content, block_order) VALUES (5, 1, 'other note', 0)")
        connection.executemany("INSERT INTO blocks(id, note_id, content, block_order) VALUES (?, 2, ?, ?)", [(10 + index, line, index) for index, line in enumerate(lines)])
    return client


def add(client, content, before=None, block_id=NEW, note_id=2):
    return client.put(f"/notes/{note_id}/blocks/{block_id}", json={"content": content, "before": before})


def stored(client, note_id=2):
    [found] = [item for item in client.get("/notes").get_json() if item["id"] == note_id]
    return [(block["id"], block["content"]) for block in found["blocks"]]


def everything():
    return rows("SELECT * FROM notes ORDER BY id"), rows("SELECT * FROM blocks ORDER BY id"), rows("SELECT name, sql FROM sqlite_master ORDER BY name")


def test_first_line_of_an_empty_note():
    client = note()
    response = add(client, "typed by hand")
    assert response.status_code == 200, response.data
    assert [block["content"] for block in response.get_json()["blocks"]] == ["typed by hand"]
    assert stored(client) == [(NEW, "typed by hand")]


def test_position_before_a_line_or_at_the_end():
    for before, expected in ((10, [NEW, 10, 11, 12]), (11, [10, NEW, 11, 12]), (12, [10, 11, NEW, 12]), (None, [10, 11, 12, NEW])):
        client = note("a", "b", "c")
        schema = everything()[2]
        assert add(client, "new", before).status_code == 200
        assert [block_id for block_id, _ in stored(client)] == expected
        assert dict(stored(client)) == {10: "a", 11: "b", 12: "c", NEW: "new"}, "existing ids and text must not change"
        assert rows("SELECT block_order FROM blocks WHERE note_id = 2 ORDER BY block_order") == [(0,), (1,), (2,), (3,)]
        assert stored(client, 1) == [(5, "other note")]
        assert everything()[2] == schema, "no schema change"


def test_text_is_kept_exactly_when_added_and_when_edited():
    client = note("a")
    add(client, HTML)
    assert stored(client)[-1] == (NEW, HTML)
    assert client.patch(f"/blocks/{NEW}", json={"content": HTML + "!"}).status_code == 200
    assert stored(client)[-1] == (NEW, HTML + "!"), "editing a line must not strip its indentation"


def test_a_retry_never_adds_a_second_line():
    client = note("a", "b")
    for text in ("new", "new", "new, corrected before the retry"):
        assert add(client, text, 11).status_code == 200
    client = app.app.test_client()  # nothing is remembered outside the database
    assert add(client, "final", 11).status_code == 200
    assert stored(client) == [(10, "a"), (NEW, "final"), (11, "b")]
    assert add(client, "final", 10).status_code == 200
    assert [block_id for block_id, _ in stored(client)] == [10, NEW, 11], "a retry must not move the line"


def test_bad_requests_change_nothing():
    client = note("a", "b")
    before = everything()
    for response, status in (
        (add(client, "   \n"), 400), (add(client, None), 400), (add(client, 5), 400), (client.put(f"/notes/2/blocks/{NEW}", json={}), 400),
        (add(client, "new", block_id=2**53), 400), (add(client, "new", block_id=0), 400),
        (add(client, "new", note_id=99), 404),
        (add(client, "new", before=5), 409), (add(client, "new", before=12345), 409),  # a line of another note, and a missing one
        (add(client, "new", block_id=5), 409),  # an id that belongs to another note
    ):
        assert response.status_code == status, (response.status_code, status, response.data)
        assert response.get_json()["error"]
        assert everything() == before


def test_a_failure_halfway_leaves_the_note_as_it_was():
    client = note("a", "b", "c")
    with db.connect() as connection:
        connection.execute("CREATE TRIGGER full BEFORE UPDATE ON blocks WHEN OLD.id = 12 BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END")
    before = everything()
    assert add(client, "new", 11).status_code == 500
    assert everything() == before, "the line and the new order must be saved together or not at all"


def test_lines_added_at_the_same_time_all_keep_a_place():
    client = note("a", "b")
    results = []
    threads = [threading.Thread(target=lambda index=index: results.append(add(app.app.test_client(), f"new {index}", 11, NEW + index).status_code)) for index in range(8)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert results == [200] * 8
    ids = [block_id for block_id, _ in stored(client)]
    assert ids[0] == 10 and ids[-1] == 11 and sorted(ids[1:-1]) == [NEW + index for index in range(8)]
    assert rows("SELECT block_order FROM blocks WHERE note_id = 2 ORDER BY block_order") == [(index,) for index in range(10)]


def test_legacy_notes_with_gaps_or_repeated_order_numbers():
    client = fresh(LEGACY + "INSERT INTO blocks(id, note_id, content, block_order) VALUES (20, 7, 'same number', 0), (21, 7, 'after a gap', 9);")
    assert add(client, "new", 20, note_id=7).status_code == 200
    assert stored(client, 7) == [(9, "old corrected line"), (NEW, "new"), (20, "same number"), (21, "after a gap")]


def test_import_a_pdf_add_a_missed_line_and_reopen():
    client, data = fresh(), pdf("ok", "missing", "blank", "ok")
    app.transcribe = lambda image: [] if image.getextrema() == (255, 255) else ["first line", "third line"]
    first, blank, last = send(client, data, "notebook.pdf").get_json()
    assert add(client, "second line", first["blocks"][1]["id"], NEW, first["id"]).status_code == 200
    assert add(client, HTML, None, NEW + 1, blank["id"]).status_code == 200
    assert client.patch(f"/blocks/{NEW}", json={"content": "second line, corrected"}).status_code == 200

    db.init_db()  # what a restart does
    notes = {note["id"]: note for note in app.app.test_client().get("/notes").get_json()}
    text = {key: [block["content"] for block in note["blocks"]] for key, note in notes.items()}
    assert text == {first["id"]: ["first line", "second line, corrected", "third line"], blank["id"]: [HTML], last["id"]: ["first line", "third line"]}
    for before in (first, blank, last):
        assert notes[before["id"]]["source"] == before["source"], "adding a line must not change what the import reported"
        assert client.get(f"/uploads/{before['image_path']}").status_code == 200
    assert [page["page_number"] for page in first["source"]["failed_pages"]] == [2] and blank["source"]["blank_pages"] == [3]
    [original] = app.ORIGINALS.iterdir()
    assert original.read_bytes() == data


load_tests = function_tests(globals())

if __name__ == "__main__":
    unittest.main()
