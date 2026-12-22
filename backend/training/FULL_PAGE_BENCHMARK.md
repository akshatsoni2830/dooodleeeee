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

## How lines are found

Doooodle evens out shadows, removes a small tilt, ignores ruled lines and margins,
and turns each written row into one full-width crop. It keeps PaddleOCR's boxes and
order for columns, diagrams, and whenever the new lines would miss text that Paddle
found. Set `DOOOODLE_OCR_LAYOUT=paddle` in the shell that starts the app or benchmark
to always use Paddle's boxes.

Before that, a sideways or upside-down page is turned, unless it is unclear which way is up.

Each crop is then checked, because the handwriting reader always answers, even for a table
top or blank paper. A crop is read only if the detector finds text in it or its ink looks like
writing. It is cut at very wide blank gaps, and between lines that were merged. A reading that
repeats itself or never ends is tried once more on just the detected text. Whatever still
cannot be read stays as an empty line, so that it shows up under **Needs review**.

`DOOOODLE_OCR_LAYOUT=pieces` turns on an experimental layout that keeps columns and list rows
apart. Code mode does not use it.

## Made-up text and page turning

172 generated pages that were not used for development: public IAM handwriting and
handwriting-style fonts on ruled and folded paper, some on a cluttered table, and dense
printed pages. Every version was run once. The first version of the checks was tried on 150
other unseen pages, where 4 got worse. Two faults were fixed, and these pages are new.

Character error, with the worst page in brackets:

| Pages | Released layout + turning | **Default** | `pieces` |
| --- | ---: | ---: | ---: |
| Few lines on a cluttered table (32) | 235% (2786%) | **43%** (176%) | 34% (133%) |
| Notebook lists, columns, prices (64) | 59% (529%) | **42%** (84%) | 11% (55%) |
| Plain handwritten prose (56) | 5.9% (58%) | **5.7%** (25%) | 5.8% (25%) |
| Dense printed (20) | 34% (262%) | **25%** (75%) | 15% (74%) |
| All: made-up characters | 16.3% (2771%) | **4.9%** (157%) | 2.7% (103%) |
| All: lines missed, of 2234 | 548 | **454** | 120 |
| All: words missed | 14.5% | **12.4%** | 9.3% |

- **Default against the released layout:** 66 pages better, 5 worse, the largest by 13 points.
- **`pieces` against the default:** 88 pages better, 16 worse, by up to 59 points, mostly on
  cluttered photos. That is why it is not the default.
- **Turning:** of 450 turned copies of the earlier 150 pages, 418 came out upright, 30 were left
  alone and 2 ended upside down. None of the 322 upright pages was turned.
- **Time per page** (median, RTX 4060 laptop): handwriting 1.1 to 1.3 s before, 2.6 to 3.7 s now;
  dense printed 7.5 s before, 9.8 s now.
- **Limits:** a fluent made-up sentence passes the checks. A few real lines are left empty: 3 were
  found on the handwritten pages above. Two-column pages are still mixed up by default. The pages
  are generated, so they show failures, not accuracy on real notes.

## Accuracy pass: whole lines and punctuation

Real OCR (TrOCR small, PaddleOCR 2.10, RTX 4060 laptop) on public IAM handwriting,
with printed headers cropped away. The code was frozen in a commit before the holdout
was run, once. Lower error is better.

| 30 unseen writers, 264 lines | Before | After |
| --- | ---: | ---: |
| Character error | 32.88% | **3.72%** (95% range 2.6 to 5.1) |
| Word error | 55.45% | **11.38%** (95% range 9.0 to 14.0) |
| Characters wrong / lost / added | 465 / 2961 / 278 | 212 / 108 / 99 |
| Lines matched | 135 of 264 | 262 of 264 |
| Lines missed completely | 40 | 0 |
| Pages that got worse | | 0 of 30 |
| Median time per page | 1.4 s | 1.7 s |

- **Cause:** with labeled line crops the old code already reached 8.0%, so most of the
  error came from lines that were missed or cut up before reading.
- **Each change alone, on development pages** (34.25% before): whole lines 6.35%,
  punctuation spacing 32.72%, both 3.71%.
- **Development set:** the 18 and 12 pages from earlier pilots, so their scores show
  continuity only: 36.24% to 5.35% and 34.22% to 5.90%. Their labels store quotes as
  `&quot;`, which counts correct quotes as errors. The development figures above use
  corrected labels.
- **Holdout:** one random page from each of 30 test-split writers used in neither earlier
  set, excluding pages whose text appears in TrOCR's training split. These writers are
  now used. Pick others for the next holdout:

```text
m01-079 m01-125 m01-149 m02-048 m02-066 m02-075 m02-090 m02-112 m03-006
m03-013 m03-062 n01-031 n01-052 n02-082a n02-151 n04-202 p01-174 p02-008
p02-105 p02-109 p02-115 p02-139 p03-009 p03-012 p03-027 p03-047 p03-121
p03-135 p03-185 p06-047
```

### What still limits it

- **HTML and code:** 41% character error on unseen synthetic HTML (53% before). TrOCR
  cannot read `<`, `>`, `=` or `/` reliably.
- **Shadowed notebook photos:** two of four unseen synthetic photo pages got worse (7.4%
  to 10.2%, and 5.6% to 12.5%). No real notebook photos were measured.
- **Columns** keep the old behavior and still mix up the reading order.
- **The synthetic pages** use handwriting-style fonts. They show failures, not real accuracy.

The next experiment was the [Code reader](#code-ocr-experiment). It came from this
result: the small reader that PaddleOCR already loads scored 5.9% on the
development HTML lines, against 37% for TrOCR, but 33% against 4.4% on real handwriting.


## Code OCR experiment

Can the English reader that PaddleOCR already loads (en_PP-OCRv4) read code better than
TrOCR? Both read the same line crops. The sets and the rule for adding the mode were fixed
before any scores were seen: on real photos, at least 20% less character error than TrOCR,
a 95% range that excludes zero, and more code symbols found. Spaces are not counted, because
line crops lose indentation.

| Held-out set | Crops | TrOCR error | Paddle error | Symbols found |
| --- | --- | ---: | ---: | ---: |
| Real handwritten Python, 40 photos, 507 lines | given | 48.8% | **34.0%** | 34% to 43% |
| Same photos | whole page | 106.5% | **49.4%** | 24% to 32% |
| Synthetic HTML, 12 pages, 72 lines | whole page | 41.8% | **3.9%** | 22% to 97% |
| Synthetic prose and HTML mixed, 4 pages | whole page | 14.3% | **3.0%** | 30% to 93% |

- **Real photos:** the rule was met (difference 2 to 37 points), but a typical page gains
  little: the median goes from 34.8% to 31.1% on given crops. Paddle was worse on 16 of 40
  pages. Much of the average comes from TrOCR adding text that is not there. Only 31 of 507
  lines were exactly right (TrOCR 17), and bracket counts matched on 5 of 40 pages (TrOCR 1).
- **Symbols on real photos,** TrOCR to Paddle: `=` 2 to 109 of 159, `<` and `>` 0 to 7 of 14,
  `[ ]` 0 to 36 of 54, but quotes fell from 73 to 22 of 143.
- **Unread lines:** Paddle returned nothing for 73 of 528 whole-page lines. They are kept as
  empty lines, not dropped.
- **Cloud services** did far better on the same 40 photos: the dataset lists results that
  score 13.3% (Azure), 18.0% (AWS) and 27.1% (Google).

Real photos are from [codeocr](https://github.com/mdoumbouya/codeocr) (MIT license): 40 random
pages of 55, with 15 used to check the scripts. It is Python by students, with no writer
labels and almost no `<` or `>`, so **no real handwritten HTML was measured**. The synthetic
pages use handwriting-style fonts, which are far easier than handwriting. Sideways photos
fail in both modes. For normal handwriting keep the default reader: on IAM prose Paddle
scored 33% against 4.4%.

### Reading code from the untouched photo

Code lines are now read from the original photo instead of the contrast-boosted page. Lines are
still found the same way, and handwriting is unaffected. Whole pages, spaces ignored:

| Set | Before | After | Pages better / worse |
| --- | ---: | ---: | ---: |
| Development: 15 real Python photos | 36.5% | 34.1% | 12 / 2 |
| Held out: 40 real Python photos | 49.4% | **47.2%** (1.5 to 3.1 points less) | 33 / 3 |
| Held out: 6 synthetic code pages | 4.0% | 4.3% (one character) | 1 / 1 |

On the held-out photos, lost lines went from 159 to 145 of 507 and unread lines from 73 to 61.
Brackets stayed at 325 of 752 matched, with 31 invented instead of 39. Quotes went from 14 to 19 of 143.
The same 40 photos were used once before, to compare Code with TrOCR, so they are not completely
fresh. None of this measures real handwritten HTML.

Adding a margin around each line, to save punctuation at its edges, made reading much worse in
development (36.5% to 43.9% or more), so it was dropped.

### Compare readers on your own pages

Offline, and only totals are printed: no text and no file names. Put each photo next to a UTF-8 text
file with the same name, typed from the photo and never from OCR, in a private folder outside any
Git repository:

```powershell
python -m backend.training.compare_code "C:\DoooodlePrivate\code"
python -m backend.training.compare_code "C:\DoooodlePrivate\code" --readers notes code
```

The first command compares Code before and after this change. It reports character error, exact,
missed, extra and empty lines, and brackets and quotes matched, missed or invented. A line counts as
missed when nothing read is similar enough to it.
