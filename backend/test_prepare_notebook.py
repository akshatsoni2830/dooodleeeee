"""Synthetic checks for prepare_notebook. No real notes, OCR or network."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from backend.training import evaluate_pages

REPO = Path(__file__).parents[1]
CLI = [sys.executable, "-m", "backend.training.prepare_notebook"]


def photo(shade, kind="JPEG"):
    out = io.BytesIO()
    Image.new("RGB", (40, 30), (shade, shade, shade)).save(out, kind)
    return out.getvalue()


def phone_photo():
    out = io.BytesIO()
    main, extra = Image.new("RGB", (40, 30), "gray"), Image.new("RGB", (20, 15), "white")
    main.save(out, "MPO", save_all=True, append_images=[extra])
    return out.getvalue()


def run(folder, *, command=CLI, cwd=REPO, env=None):
    return subprocess.run([*command, str(folder)], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8")


class PrepareNotebookTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve() / "pages"
        self.folder.mkdir()
        self.manifest = self.folder / "manifest.jsonl"

    def add(self, files, folder=None):
        for name, content in files.items():
            ((folder or self.folder) / name).write_bytes(content.encode("utf-8") if isinstance(content, str) else content)

    def rows(self):
        return [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").splitlines()]

    def assert_rejected(self, *messages):
        before = {path.name: path.is_file() and path.read_bytes() for path in self.folder.iterdir()}
        result = run(self.folder)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        for message in messages:
            self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual({path.name: path.is_file() and path.read_bytes() for path in self.folder.iterdir()}, before, "a failed check must not write anything")
        return result

    def test_valid_pairs_become_rows_the_evaluator_accepts(self):
        self.add({
            "Page 1.JPG": photo(10), "page 1.txt": "\ufeffFirst line.\r\nSecond line.\r\n",  # Notepad: BOM and CRLF
            "page 2.png": photo(20, "PNG"), "page 2.TXT": "Caf\u00e9 \u0928\u094b\u091f",
            "\u092a\u0943\u0937\u094d\u0920.jpeg": photo(30), "\u092a\u0943\u0937\u094d\u0920.txt": "[blank]\r\n",
            "page 4.jpg": phone_photo(), "page 4.txt.txt": "hidden double ending",
            "desktop.ini": "", "Thumbs.db": b"\x00", "baseline.json": "{}",
        })
        result = run(self.folder)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4 pages ready (1 blank)", result.stdout)
        rows = self.rows()
        self.assertEqual([(row["image"], row["text"]) for row in rows], [
            ("Page 1.JPG", "First line.\nSecond line."), ("page 2.png", "Caf\u00e9 \u0928\u094b\u091f"),
            ("page 4.jpg", "hidden double ending"), ("\u092a\u0943\u0937\u094d\u0920.jpeg", ""),
        ])
        for row in rows:
            self.assertEqual(set(row), {"id", "image", "text"})
            self.assertRegex(row["id"], r"^page-[0-9a-f]{16}$", "ids appear in reports, so they must not contain file names")
        pages = evaluate_pages.load_pages(self.manifest)
        self.assertEqual([page.text for page in pages], [row["text"] for row in rows])
        self.assertTrue(all(page.image.is_file() for page in pages))

    def test_manifest_is_deterministic(self):
        other = self.folder.parent / "copy"
        other.mkdir()
        files = {"b.jpg": photo(1), "b.txt": "one\ntwo", "a.png": photo(2, "PNG"), "a.txt": "three"}
        self.add(files)
        self.add({name: content.replace("\n", "\r\n") + "\r\n" if isinstance(content, str) else content for name, content in reversed(files.items())}, other)
        first, second = run(self.folder), run(other)
        self.assertEqual((first.returncode, second.returncode), (0, 0), first.stderr + second.stderr)
        self.assertEqual(self.manifest.read_bytes(), (other / "manifest.jsonl").read_bytes())
        self.assertEqual(first.stdout, second.stdout)
        ids = {row["image"]: row["id"] for row in self.rows()}
        self.add({"0 new page.jpg": photo(3), "0 new page.txt": "added later"})
        self.assertEqual(run(self.folder).returncode, 0)
        self.assertEqual({row["image"]: row["id"] for row in self.rows() if row["image"] in ids}, ids, "adding a page must not rename the others")

    def test_every_pairing_problem_is_reported_at_once(self):
        self.add({
            "no text.jpg": photo(1), "no photo.txt": "secret words",
            "two texts.jpg": photo(2), "two texts.txt": "a", "two texts.jpg.txt": "b",
            "hidden.jpg": photo(3), "hidden.txt": "a", "hidden.txt.txt": "b",
            "two photos.jpg": photo(4), "two photos.png": photo(5, "PNG"), "two photos.txt": "a",
            "same a.jpg": photo(6), "same a.txt": "a", "same b.jpg": photo(6), "same b.txt": "b",
            "iphone.heic": b"x", "scan.pdf": b"x",
        })
        (self.folder / "chapter 2").mkdir()
        result = self.assert_rejected(
            "no text.jpg: no text file", "no photo.txt: no photo", "two texts.jpg, two texts.jpg.txt, two texts.txt: ",
            "hidden.jpg, hidden.txt, hidden.txt.txt: ", "two photos.jpg, two photos.png, two photos.txt: ",
            "same b.jpg: the same photo as same a.jpg", "iphone.heic: ", "scan.pdf: ", "chapter 2: ", "9 problems",
        )
        self.assertNotIn("secret words", result.stdout + result.stderr, "messages must not show note text")

    def test_unusable_text_and_photos_are_rejected(self):
        good = {f"{name}.jpg": photo(index) for index, name in enumerate(("empty", "utf16", "ansi", "nul", "damaged"))}
        self.add({
            **good, "empty.txt": " \r\n", "utf16.txt": "text".encode("utf-16"), "ansi.txt": "Caf\u00e9".encode("cp1252"),
            "nul.txt": "text".encode("utf-16-le"), "damaged.txt": "Caf\ufffd",
            "cut off.jpg": photo(50)[:300], "cut off.txt": "a", "not a photo.png": b"hello", "not a photo.txt": "a",
            "renamed.jpg": photo(60, "BMP"), "renamed.txt": "a",
        })
        self.assert_rejected(
            "empty.txt: empty", "utf16.txt: not saved as UTF-8", "ansi.txt: not saved as UTF-8", "nul.txt: ", "damaged.txt: ",
            "cut off.jpg: ", "not a photo.png: ", "renamed.jpg: ", "8 problems",
        )

    def test_an_empty_folder_and_a_missing_folder_are_errors(self):
        self.assert_rejected("no photos")
        self.assertEqual(run(self.folder / "missing").returncode, 2)

    def test_a_failed_check_warns_that_the_old_manifest_is_stale(self):
        self.add({"a.jpg": photo(1), "a.txt": "a"})
        self.assertEqual(run(self.folder).returncode, 0)
        self.add({"b.jpg": photo(2)})
        self.assert_rejected("b.jpg: no text file", "manifest.jsonl is out of date")

    def test_folders_inside_git_are_refused(self):
        self.add({"a.jpg": photo(1), "a.txt": "a"})
        for marker in ("folder", "file"):  # a worktree has a .git file
            git = self.folder.parent / ".git"
            git.mkdir() if marker == "folder" else git.write_text("gitdir: elsewhere")
            self.assert_rejected("Git repository")
            git.rmdir() if marker == "folder" else git.unlink()
        self.assertEqual(run(REPO).returncode, 2)

    def test_windows_style_folders_and_moved_folders_work(self):
        folder = self.folder / "My notes \u0928\u094b\u091f & (2026)"
        folder.mkdir()
        self.add({"unit 1.2 page.jpg": photo(1), "unit 1.2 page.txt": "a"}, folder)
        forms = [str(folder), str(folder) + os.sep, str(folder).replace("\\", "/")]
        if os.name == "nt":
            forms += [str(folder) + '"', str(folder).upper()]  # PowerShell passes "C:\My notes\" with the quote stuck on
        outputs = set()
        for form in forms:
            result = run(form)
            self.assertEqual(result.returncode, 0, (form, result.stderr))
            outputs.add((folder / "manifest.jsonl").read_bytes())
        environment = {**os.environ, "PYTHONPATH": str(REPO)}
        self.assertEqual(run(folder.name, cwd=folder.parent, env=environment).returncode, 0, "relative paths work too")
        outputs.add((folder / "manifest.jsonl").read_bytes())
        self.assertEqual(len(outputs), 1)
        [row] = [json.loads(line) for line in outputs.pop().splitlines()]
        self.assertEqual(row["image"], "unit 1.2 page.jpg", "no drive, folder or backslash may leak into the manifest")
        moved = folder.rename(self.folder / "moved")
        [page] = evaluate_pages.load_pages(moved / "manifest.jsonl")
        self.assertTrue(page.image.is_file())

    def test_the_existing_evaluator_scores_the_manifest(self):
        self.add({"a.jpg": photo(1), "a.txt": "Hello world.", "b.png": photo(2, "PNG"), "b.txt": "[blank]"})
        self.assertEqual(run(self.folder).returncode, 0)
        predictions = self.folder.parent / "predictions.jsonl"
        predictions.write_text("".join(json.dumps({"id": row["id"], "text": row["text"]}) + "\n" for row in self.rows()), encoding="utf-8")
        evaluator = [sys.executable, "-m", "backend.training.evaluate_pages", "--predictions", str(predictions), "--manifest"]
        report = json.loads(run(self.manifest, command=evaluator).stdout)
        self.assertEqual((report["pages"], report["cer"], report["wer"]), (2, 0, 0))
        self.assertTrue(report["page_results"][1]["blank_reference"])

        seen = []
        with patch.object(evaluate_pages, "predict_with_production_ocr", lambda page: seen.append(page.image.name) or "Hello world."), patch("sys.stdout", io.StringIO()) as out:
            evaluate_pages.main(["--manifest", str(self.manifest)])  # the real path, which opens the photos
        self.assertEqual(seen, ["a.jpg", "b.png"])
        self.assertEqual(json.loads(out.getvalue())["mode"], "production_image_ocr")

    def test_it_never_loads_ocr_or_uses_the_network(self):
        self.add({"a.jpg": photo(1), "a.txt": "typed by hand", "b.jpg": photo(2)})
        guard = (
            "import sys, socket, runpy\n"
            "for name in ('backend.ocr', 'backend.app', 'backend.db', 'torch', 'transformers', 'paddleocr'): sys.modules[name] = None\n"
            "def refuse(*a, **k): raise SystemExit('network used')\n"
            "socket.socket = socket.create_connection = socket.getaddrinfo = refuse\n"
            "sys.argv = ['prepare_notebook', sys.argv[1]]\n"
            "runpy.run_module('backend.training.prepare_notebook', run_name='__main__')\n"
        )
        blocked = run(self.folder, command=[sys.executable, "-c", guard])
        self.assertEqual(blocked.returncode, 2, blocked.stderr)
        self.assertIn("b.jpg: no text file", blocked.stderr)
        self.assertFalse((self.folder / "b.txt").exists(), "missing text must be typed, never generated")
        (self.folder / "b.jpg").unlink()
        self.assertEqual(run(self.folder, command=[sys.executable, "-c", guard]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
