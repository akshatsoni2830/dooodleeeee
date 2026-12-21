# Full-page OCR benchmark

The cropped-line IAM scores in the [README](../../README.md) measure only the
recognizer. They do not measure missed lines, bad crops, reading order or
quality on camera scans and PDFs.

## Freeze a page-level test set

Use public data permitted for the benchmark. Keep writers **and documents**
separate from training and development. Use complete, uncropped pages with
human-verified ground truth in the intended reading order, including any
truly blank controls. Label consistently before running OCR, not by correcting
its outputs after seeing the score. Do not commit scans, private notes or
generated transcripts. Keep any working data and reports outside the repo.

The UTF-8 JSONL manifest has one object per page. Image paths are relative to
the manifest. Use unique IDs without names; PNG, JPEG and WebP are supported.

```json
{"id":"page-001","image":"pages/page-001.png","text":"First line.\nSecond line."}
```

## Run a real baseline

From the repo root in the backend environment:

```sh
python -m backend.training.evaluate_pages --manifest /path/to/pages.jsonl > /path/to/baseline.json
```

The benchmark runs production OCR with the same image preprocessing as the
image path of `POST /notes`. That path currently calls `clean_page` before
`transcribe`, which calls `clean_page` again. This is deliberate baseline
parity, not a recommendation; compare one pass versus two separately on a
held-out set. This runs detection, cropping and recognition on full images.
It doesn't upload anything, touch the notes database, or cover PDF rendering
and UI behavior. The normal model loaders may need their weights cached or
may download them on first use.

Record the repo commit, dataset version, model/checkpoint version (custom or
pretrained), OCR package versions, and hardware with each run. Compare changes
on the same held-out pages. Do not use this baseline to select models on the
final test set; use a separate development split.

CER/WER are fractional micro averages: sum of edit distances divided by total
reference characters/words. Reports preserve case, punctuation and order,
normalize to Unicode NFC, and collapse whitespace. Blank-page false positives
still increase edit counts; a zero total denominator produces null, not an
artificial zero. Reports contain counts and page IDs, not text or image paths.

## Model-free scoring smoke test

`--predictions` instead reads a JSONL file of supplied `id` and `text`
records. The ID set must match the manifest exactly. This allows testing
the scoring path with synthetic data without model downloads:

```sh
python -m unittest backend.test_evaluate_pages
```

Supplied predictions are explicitly labeled in the report; they do not measure
real OCR accuracy.
