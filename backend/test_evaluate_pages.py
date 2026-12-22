import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.training.evaluate_pages import build_report, load_pages, Page, predict_with_production_ocr


class PageBenchmarkTests(unittest.TestCase):
    def test_page_weighted_counts_include_insertions_on_blank_pages(self):
        pages = [
            Page("a", Path("a.png"), "a"),
            Page("b", Path("b.png"), "long gold"),
            Page("blank", Path("blank.png"), ""),
        ]
        predictions = {"a": "", "b": "long gold", "blank": "x"}
        report = build_report(pages, lambda p: predictions[p.id], mode="test")
        self.assertEqual(report["cer"], 2 / 10)
        self.assertEqual(report["wer"], 2 / 3)
        self.assertEqual(report["totals"]["character_edits"], 2)
        self.assertTrue(report["page_results"][2]["blank_reference"])

    def test_empty_denominator_does_not_hide_insertions(self):
        report = build_report([Page("blank", Path("blank.png"), "")], lambda _: "extra", mode="test")
        self.assertIsNone(report["cer"])
        self.assertIsNone(report["wer"])
        self.assertEqual(report["totals"]["character_edits"], 5)

    def test_missing_and_invalid_manifest_rows_fail(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.jsonl"
            cases = [
                ("", "no records"),
                ('{"id":"a","image":"/scan.png","text":"a"}\n', "expected a relative"),
                ('{"id":"a","image":"scan.pdf","text":"a"}\n', "expected a relative"),
                ('{"id":"a","image":"scan.png","text":1}\n', "expected image path and string text"),
                ('{"id":"a","image":"a.png","text":"x"}\n' * 2, "duplicate id"),
            ]
            for contents, message in cases:
                with self.subTest(message=message):
                    path.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_pages(path)

    def test_cli_scores_synthetic_pages_and_rejects_bad_prediction_ids(self):
        with TemporaryDirectory() as folder:
            manifest, predictions = Path(folder) / "pages.jsonl", Path(folder) / "predictions.jsonl"
            manifest.write_text(
                '{"id":"001","image":"full.png","text":"Caf\\u00e9!\\nsecond line"}\n',
                encoding="utf-8",
            )
            predictions.write_text(
                '{"id":"001","text":"Cafe\\u0301!  second line"}\n',
                encoding="utf-8",
            )
            command = [
                sys.executable, "-m", "backend.training.evaluate_pages",
                "--manifest", str(manifest), "--predictions", str(predictions),
            ]
            success = subprocess.run(command, check=True, capture_output=True, text=True)
            report = json.loads(success.stdout)
            self.assertEqual(report["mode"], "supplied_predictions")
            self.assertEqual(report["cer"], 0)
            self.assertEqual(report["wer"], 0)
            self.assertNotIn("second line", success.stdout)
            predictions.write_text('{"id":"extra","text":"made up"}\n', encoding="utf-8")
            invalid = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Prediction IDs must match", invalid.stderr)
            self.assertFalse(invalid.stdout)

    def test_production_adapter_cleans_the_image_before_transcribing(self):
        opened = MagicMock()
        image = opened.__enter__.return_value
        image_api = SimpleNamespace(open=MagicMock(return_value=opened))
        turned, cleaned = object(), object()
        ocr = SimpleNamespace(
            upright=MagicMock(return_value=turned),
            clean_page=MagicMock(return_value=cleaned),
            transcribe=MagicMock(return_value=["first", "second"]),
        )
        with patch.dict(sys.modules, {"PIL": SimpleNamespace(Image=image_api), "backend.ocr": ocr}):
            path = Path("scan.png")
            self.assertEqual(predict_with_production_ocr(Page("a", path, "")), "first\nsecond")
            image_api.open.assert_called_once_with(path)
            ocr.upright.assert_called_once_with(image)
            ocr.clean_page.assert_called_once_with(turned)
            ocr.transcribe.assert_called_once_with(cleaned)

    def test_wrong_line_order_and_punctuation_are_penalized(self):
        page = Page("p", Path("p.png"), "First line.\nSecond line.")
        result = build_report([page], lambda _: "Second line.\nFirst line", mode="test")
        self.assertGreater(result["cer"], 0)
        self.assertGreater(result["wer"], 0)


if __name__ == "__main__":
    unittest.main()
