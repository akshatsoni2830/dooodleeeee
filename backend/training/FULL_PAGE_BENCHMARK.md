# Full-page OCR benchmark

The cropped-line IAM scores in the [README](../../README.md) measure only the
recognizer. They do not measure missed lines, bad crops, reading order or
quality on camera scans and PDFs.

To test your own notebook privately on Windows, follow
[this short guide](PRIVATE_NOTEBOOK_BENCHMARK.md); it checks your files and writes the
manifest for you.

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

## Oracle crops: isolate the source of errors

For diagnosis, add a `lines` array to each manifest record. Put the lines in
human reading order. Each `box` is `[left, top, right, bottom]` in full-page
integer pixels **after EXIF orientation**; right and bottom are exclusive.
The existing page `text` must equal the line texts joined in order after
normalization. Use `lines: []` and `text: ""` for blank controls.

```json
{"id":"page-001","image":"pages/page-001.png","text":"First line.\nSecond line.","lines":[{"box":[15,40,200,68],"text":"First line."},{"box":[17,85,228,112],"text":"Second line."}]}
```

```sh
python -m backend.training.evaluate_oracle_pages --manifest /path/to/pages.jsonl > /path/to/oracle.json
```

- **End to end**: the production image path with detector boxes and output order.
- **Oracle crops**: the same OCR model and twice-cleaned page, with labeled
  boxes and order. Useful as a recognition diagnostic, not a guaranteed upper
  bound: differences in crop padding or annotation can help or hurt detection-
  based recognition.
- **Geometry**: precision and recall use one-to-one maximum-cardinality matches
  on axis-aligned crop bounding boxes at IoU ≥ 0.5 by default (override with
  `--iou-threshold`). The detector count includes every crop candidate, even
  when the recognizer returns an empty string. Reading-order inversion rate
  counts the fraction of matched within-page pairs returned in reverse order;
  unmatched lines affect precision/recall, not this order score. Undefined
  rates are null. Geometry is not inferred from OCR text.

No ground truth, predictions, or scan paths are written to the report. Synthetic
fixtures check the implementation, not real accuracy. Run both fixture suites:

```sh
python -m unittest backend.test_evaluate_pages backend.test_evaluate_oracle_pages
```

## Clean-page layout comparison

Doooodle tries grouped full-width line crops on clean, regular single-column
pages. Ambiguous layouts, ruled pages, mixed diagrams, and strong column gutters
keep Paddle's candidate boxes and order. This is a conservative geometry
heuristic, not a classifier for every kind of handwriting or layout. The
recognition model and preprocessing are unchanged. To force the historical
Paddle layout in an otherwise identical run, set `DOOOODLE_OCR_LAYOUT=paddle`
in the shell that starts the app or benchmark, then restart it. Clear the
setting to return to automatic layout.
