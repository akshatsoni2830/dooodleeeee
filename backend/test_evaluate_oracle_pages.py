from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from backend.training import evaluate_oracle_pages as oracle
from backend.training.evaluate_pages import Page


class OracleTests(unittest.TestCase):
    def test_matching_can_reassign_a_candidate_to_avoid_false_miss(self):
        self.assertEqual(
            oracle.match_lines([(1, 0, 11, 10), (5, 0, 15, 10)],
                               [(5, 0, 15, 10), (0, 0, 10, 10)], 0.4),
            {0: 1, 1: 0},
        )
        self.assertEqual(
            oracle.match_lines([(4, 0, 14, 10), (5, 0, 15, 10)],
                               [(5, 0, 15, 10), (0, 0, 10, 10)], 0.4),
            {0: 1, 1: 0},
        )

    def test_duplicate_candidate_is_not_a_second_match(self):
        box = (0, 0, 10, 10)
        self.assertEqual(oracle.line_counts([box, box], [box], 0.5), {
            "detected_lines": 2, "reference_lines": 1, "matched_lines": 1,
            "matched_line_pairs": 0, "reversed_line_pairs": 0,
        })

    def test_cli_separates_accuracy_geometry_and_order_without_exposing_text(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "page.png").touch()
            manifest = root / "pages.jsonl"
            x, y = (0, 0, 12, 5), (0, 6, 12, 11)
            manifest.write_text(json.dumps({
                "id": "p", "image": "page.png", "text": "Alpha secret.\nBeta.",
                "lines": [{"box": x, "text": "Alpha secret."}, {"box": y, "text": "Beta."}],
            }) + "\n", encoding="utf-8")
            fake = oracle.OCRResult([y, x, (20, 0, 25, 5)], ["Beta.", "Alpha secret.", ""],
                                    ["Alpha secret.", "Beta."])
            stdout = StringIO()
            with patch.object(oracle, "run_production_with_oracle", return_value=fake), redirect_stdout(stdout):
                oracle.main(["--manifest", str(manifest)])
            report = json.loads(stdout.getvalue())
            self.assertGreater(report["end_to_end"]["cer"], 0)
            self.assertEqual(report["oracle_crops"]["cer"], 0)
            self.assertEqual(report["geometry"]["precision"], 2 / 3)
            self.assertEqual(report["geometry"]["recall"], 1)
            self.assertEqual(report["geometry"]["matched_pair_inversion_rate"], 1)
            self.assertNotIn("Alpha secret.", stdout.getvalue())

    def test_blank_page_false_detection(self):
        sample = oracle.AnnotatedPage(Page("blank", Path("blank.png"), ""), [])
        detector = lambda _: oracle.OCRResult([(1, 1, 2, 2)], ["hallucination"], [])
        report = oracle.evaluate([sample], detector, 0.5)
        self.assertEqual(report["geometry"]["precision"], 0)
        self.assertIsNone(report["geometry"]["recall"])
        self.assertIsNone(report["geometry"]["matched_pair_inversion_rate"])
        self.assertGreater(report["end_to_end"]["totals"]["character_edits"], 0)
        with self.assertRaisesRegex(ValueError, "IoU threshold"):
            oracle.evaluate([sample], detector, 0)

    def test_contract_rejects_wrong_order_invalid_boxes_and_nonstring_text(self):
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "pages.jsonl"
            cases = [
                ([{"box": [0, 0, 4, 4], "text": "bad order"}], "reading order"),
                ([{"box": [0, 0, True, 4], "text": "a"}], "four integer"),
                ([{"box": [0, 3, 4, 2], "text": "a"}], "invalid or empty"),
                ([{"box": [0, 0, 4, 4], "text": 1}], "nonempty text"),
            ]
            for lines, expected in cases:
                with self.subTest(expected=expected):
                    manifest.write_text(json.dumps({
                        "id": "p", "image": "scan.png", "text": "a", "lines": lines,
                    }), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, expected):
                        oracle.load_annotated_pages(manifest)

    def test_uses_same_twice_cleaned_image_for_both_crop_sources(self):
        sample = oracle.AnnotatedPage(Page("p", Path("p.png"), "a"), [
            oracle.Line((1, 1, 4, 3), "a"),
        ])
        opened = MagicMock()
        first = object()
        ready = SimpleNamespace(size=(8, 10))
        image = SimpleNamespace(open=MagicMock(return_value=opened))
        found = [(0, 0, 4, 3)]
        ocr = SimpleNamespace(
            clean_page=MagicMock(side_effect=[first, ready]),
            detect_line_boxes=MagicMock(return_value=found),
            recognize_crops=MagicMock(side_effect=[["x"], ["a"]]),
        )
        with patch.dict(sys.modules, {"PIL": SimpleNamespace(Image=image), "backend.ocr": ocr}):
            self.assertEqual(oracle.run_production_with_oracle(sample),
                             oracle.OCRResult(found, ["x"], ["a"]))
        self.assertEqual(ocr.clean_page.call_args_list[1].args, (first,))
        ocr.detect_line_boxes.assert_called_once_with(ready)
        self.assertEqual([call.args for call in ocr.recognize_crops.call_args_list],
                         [(ready, found), (ready, [(1, 1, 4, 3)])])

    def test_outside_image_label_fails_before_running_detector(self):
        sample = oracle.AnnotatedPage(Page("p", Path("p.png"), "a"), [
            oracle.Line((0, 0, 9, 1), "a"),
        ])
        image = SimpleNamespace(open=MagicMock())
        ocr = SimpleNamespace(clean_page=MagicMock(return_value=SimpleNamespace(size=(8, 10))),
                              detect_line_boxes=MagicMock(), recognize_crops=MagicMock())
        with patch.dict(sys.modules, {"PIL": SimpleNamespace(Image=image), "backend.ocr": ocr}):
            with self.assertRaisesRegex(ValueError, "outside the oriented image"):
                oracle.run_production_with_oracle(sample)
        ocr.detect_line_boxes.assert_not_called()


if __name__ == "__main__":
    unittest.main()
