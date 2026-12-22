"""Checks for the experimental Code choice at import. No models are loaded. Run: python backend/test_code_mode.py"""
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent))
from api_fixture import ModelUnavailable, app, files, fresh, function_tests, pdf, photo, rows  # noqa: E402
from PIL import Image  # noqa: E402

MIXED = ["An HTML link needs an address :", '<a href = "page.html" >Next</a', "", "x=1 ;  if(a<b", "Every tag , must be closed ."]


def send(client, name="page.jpg", data=None, **form):
    return client.post("/notes", data={"scan": (io.BytesIO(data or photo()), name), **form})


def forbidden(image):
    raise AssertionError("the other reader must not run")


def texts(note):
    return [block["content"] for block in note["blocks"]]


def test_handwriting_stays_the_default_and_is_unchanged():
    replies = []
    for form in ({}, {"mode": "text"}, {"mode": ""}):
        client = fresh()
        app.transcribe_code = forbidden
        response = send(client, **form)
        assert response.status_code == 201, response.data
        [note] = response.get_json()
        replies.append({key: value for key, value in note.items() if key not in ("image_path", "created_at")})
        assert "reader" not in note and texts(note) == ["a synthetic line"]
    assert replies[0] == replies[1] == replies[2]


def test_code_is_stored_exactly_as_read_with_unread_lines_in_place():
    client = fresh()
    app.transcribe, app.transcribe_code = forbidden, lambda image: ["", *MIXED]
    [note] = send(client, mode="code").get_json()
    assert note["reader"] == "code"
    assert texts(note) == ["", *MIXED], "nothing may be repaired, respaced or dropped"
    assert note["title"] == MIXED[0]
    [stored] = client.get("/notes").get_json()
    assert texts(stored) == ["", *MIXED]


def test_pdf_pages_all_use_the_chosen_reader():
    client = fresh()
    app.transcribe = forbidden
    notes = send(client, "pages.pdf", pdf("ok", "missing", "ok"), mode="code").get_json()
    assert [(note["reader"], texts(note)) for note in notes] == [("code", ["<p>synthetic</p>"])] * 2
    assert [page["page_number"] for page in notes[0]["source"]["failed_pages"]] == [2]


def test_unsupported_mode_is_refused_before_anything_is_read_or_stored():
    client = fresh()
    app.transcribe = app.transcribe_code = forbidden
    for mode in ("html", "CODE", "auto"):
        response = send(client, mode=mode)
        assert response.status_code == 400 and "not supported" in response.get_json()["error"]
    assert files() == [] and rows("SELECT count(*) FROM notes") == [(0,)]


def test_unavailable_code_reader_is_reported_and_never_replaced():
    def unavailable(image):
        raise ModelUnavailable("PaddleOCR is unavailable.")

    client = fresh()
    app.transcribe, app.transcribe_code = forbidden, unavailable
    response = send(client, mode="code")
    assert response.status_code == 503 and "PaddleOCR is unavailable" in response.get_json()["error"]
    assert files() == [] and rows("SELECT count(*) FROM notes") == [(0,)]


def test_each_reader_uses_the_same_lines_and_only_its_own_recognizer():
    sys.path.insert(0, str(Path(__file__).parents[1]))
    stub = types.ModuleType("torch")
    with patch.dict(sys.modules, {"torch": sys.modules.get("torch", stub)}):
        from backend import ocr
    boxes = [(0, 0, 50, 20), (0, 20, 50, 40), (0, 40, 50, 60)]
    engine = types.SimpleNamespace(ocr=MagicMock(side_effect=[[[("x  = 1 ;", 0.11)]], [[("", 0.0)]], [None]]))
    page = Image.new("L", (60, 60), 255)
    with patch.object(ocr, "detect_lines", return_value=[[box] for box in boxes]), patch.object(ocr, "tilt", return_value=0.0), patch.object(ocr, "straighten", side_effect=lambda image: image), patch.object(ocr, "detector", return_value=engine):
        with patch.object(ocr, "recognize_crops", side_effect=AssertionError("TrOCR must not run")):
            assert ocr.transcribe_code(page) == ["x  = 1 ;", "", ""], "low scores and empty lines are kept, and spacing is untouched"
        assert all(call.kwargs == {"det": False, "cls": False} for call in engine.ocr.call_args_list) and engine.ocr.call_count == 3
        with patch.object(ocr, "recognize_crops", return_value=["prose", "", "more"]) as recognize:
            assert ocr.transcribe(page) == ["prose", "more"]
        assert recognize.call_args.args[1] == boxes and engine.ocr.call_count == 3
    apart = [[boxes[0], (900, 0, 950, 20)], [boxes[1], (900, 20, 950, 40)], [boxes[2]]]
    with patch.object(ocr, "detect_lines", return_value=apart), patch.object(ocr, "straighten", side_effect=lambda image: image), patch.object(ocr, "recognize_crops", return_value=["milk", "2.50", "", "7", ""]):
        assert ocr.transcribe(page) == ["milk 2.50", "7"], "a number at the right stays on its line, and is kept when the rest cannot be read"


def test_code_reads_the_untouched_photo_and_handwriting_the_cleaned_page():
    client, seen = fresh(), {}
    app.clean_page = lambda image: image.convert("1")
    app.transcribe, app.transcribe_code = (lambda image: seen.setdefault("text", image.mode) and ["a"]), (lambda image: seen.setdefault("code", image.mode) and ["a"])
    try:
        assert send(client).status_code == send(client, mode="code").status_code == 201
    finally:
        app.clean_page = sys.modules["ocr"].clean_page
    assert seen == {"text": "1", "code": "RGB"}


def test_code_crops_come_from_the_photo_unless_boosted_is_asked_for():
    with patch.dict(sys.modules, {"torch": sys.modules.get("torch", types.ModuleType("torch"))}):
        from backend import ocr
    photo_, seen = Image.new("L", (60, 40), 100), []
    engine = types.SimpleNamespace(ocr=lambda crop, **options: seen.append(int(crop[0, 0, 0])) or [[("x", 0.9)]])
    with patch.object(ocr, "clean_page", side_effect=lambda image: image.point(lambda value: 250)), patch.object(ocr, "tilt", return_value=0.0), patch.object(ocr, "detect_line_boxes", return_value=[(0, 0, 60, 20)]), patch.object(ocr, "detector", return_value=engine):
        ocr.transcribe_code(photo_)
        ocr.transcribe_code(photo_, boosted=True)
    assert seen == [100, 250]


load_tests = function_tests(globals())

if __name__ == "__main__":
    unittest.main()
