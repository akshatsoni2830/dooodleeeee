"""Checks for the offline reader comparison. Synthetic text only. Run: python -m unittest backend.test_compare_code"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from backend.training import compare_code

TRUTH = '<p id="a">\n    (x[1])\nplain words\n</p>\n'


class CompareCodeTests(unittest.TestCase):
    def test_lines_and_symbols_are_counted_by_alignment(self):
        perfect = compare_code.score(TRUTH, ['<p id="a">', "(x[1])", "plain words", "</p>"])
        self.assertEqual((perfect["exact_lines"], perfect["character_edits"], perfect["brackets_matched"], perfect["quotes_matched"]), (4, 0, 8, 2))
        read = compare_code.score(TRUTH, ["<p id='a\">", "", "x[1])}", "</p>", "9999999999999999"])
        self.assertEqual({key: read[key] for key in ("exact_lines", "missed_lines", "extra_lines", "empty_lines")}, {"exact_lines": 1, "missed_lines": 1, "extra_lines": 1, "empty_lines": 1})
        self.assertEqual([read[f"brackets_{kind}"] for kind in ("matched", "missed", "invented")], [7, 1, 1])  # "(" lost, "}" invented
        self.assertEqual([read[f"quotes_{kind}"] for kind in ("matched", "missed", "invented")], [1, 1, 1])  # " read as '

    def test_nothing_read_counts_every_line_as_missed(self):
        empty = compare_code.score(TRUTH, ["", ""])
        self.assertEqual((empty["missed_lines"], empty["empty_lines"], empty["character_edits"]), (4, 2, empty["characters"]))

    def run_cli(self, folder, readers=None):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(compare_code, "available_readers", return_value=readers or {}), redirect_stdout(out), redirect_stderr(err):
            try:
                compare_code.main([str(folder)])
            except SystemExit as exc:
                return exc.code, out.getvalue(), err.getvalue()
        return 0, out.getvalue(), err.getvalue()

    def test_only_totals_are_printed_and_nothing_is_written(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            for page in ("secret-one", "secret-two"):
                Image.new("L", (40, 30), 255).save(folder / f"{page}.png")
                (folder / f"{page}.txt").write_text(TRUTH, encoding="utf-8-sig")
            before = sorted(path.name for path in folder.iterdir())
            code, out, err = self.run_cli(folder, {"code-before": lambda image: ["<p>"], "code": lambda image: TRUTH.splitlines()})
            self.assertEqual((code, err, sorted(path.name for path in folder.iterdir())), (0, "", before))
            report = json.loads(out)
            self.assertEqual(report["second_reader"], {"better_pages": 2, "worse_pages": 0, "same_pages": 0})
            self.assertEqual((report["code"]["character_error"], report["code"]["pages"]), (0, 2))
            for private in ("secret", "plain", "words", name):
                self.assertNotIn(private, out)

    def test_unusable_folders_are_refused_without_naming_files(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            self.assertIn("0 photos", self.run_cli(folder)[2])
            Image.new("L", (40, 30), 255).save(folder / "secret.png")
            for content, message in ((None, "1 without a partner"), (b"", "empty"), (b"caf\xe9", "UTF-8")):
                if content is not None:
                    (folder / "secret.txt").write_bytes(content)
                code, out, err = self.run_cli(folder)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err)
                self.assertNotIn("secret", err)
            (folder / ".git").mkdir()
            self.assertIn("Git repository", self.run_cli(folder)[2])


if __name__ == "__main__":
    unittest.main()
