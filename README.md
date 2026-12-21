# Doooodle

Local-first web app that converts scanned English handwritten notes into editable blocks on a date-organized infinite canvas.

## Run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
pip install -r backend\requirements-gpu.txt
python backend\app.py
```

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. Files and SQLite data remain in `backend/data/` and `backend/uploads/`.

Each upload is kept unchanged in `backend/data/originals/`, which the API never serves; `backend/uploads/`
holds the processed previews. If some pages of a PDF cannot be read, the good pages are imported and the
failed page numbers are shown. A page that only looks blank is imported and labelled. Starting the API adds two tables to an existing database and changes no
existing table. To run every backend test on synthetic
files and throwaway databases, run `python -m unittest discover -b -s backend -t .` from the repo folder.

The frontend connects to the API on `http://localhost:5000` by default. No environment
file or public tunnel is needed for a local run. If your existing checkout has
`frontend/.env.local` with an old URL, remove the `NEXT_PUBLIC_API_URL` setting to
restore the local default.

To deliberately use another API, copy `frontend/.env.example` to
`frontend/.env.local`, set `NEXT_PUBLIC_API_URL`, and restart the frontend (or
rebuild it for production). Only use a server you trust with your scan files
and notes. The local data paths above refer to the machine running the API.

**Needs review** lists pages that look blank, have no text or sit next to a PDF page that failed, plus
lines you flag as wrong. It does not judge whether other text is correct. Flags are kept only in the
browser, per app and API address, and never reach the API or the database.

If OCR missed a line, open the note and choose **Add missing line** where it belongs, then type it
while looking at the scan. Text is kept exactly as typed, including indentation.

To check note edits and upload messages, leave the frontend running and run `npm test` in
`frontend`. It needs Google Chrome, and it fakes the API in the browser, so your notes are never
touched. Set `APP_URL` if the frontend is not on `http://localhost:3000`.

## Handwriting model

For detection and recognition together on complete scans, see the
[full-page OCR benchmark](backend/training/FULL_PAGE_BENCHMARK.md).

The API loads `backend/models/trocr-custom/` if present, falling back to the pretrained
`microsoft/trocr-small-handwritten` checkpoint otherwise. Both are TrOCR fine-tuned on IAM
(a standard multi-writer English handwriting benchmark, ~500 writers) so accuracy generalizes
across handwriting styles rather than being tuned to one person.

| model | CER | WER |
| --- | ---: | ---: |
| pretrained checkpoint (Microsoft's own fine-tune) | 6.33% | 14.27% |
| `train.py --iam` retrain, loss bugs fixed (this repo's custom model) | **4.79%** | **11.52%** |

Measured on the full IAM held-out test split (2,915 lines), see `backend/reports/evaluation-v4-fixed-loss-iam-finetune.json`.

Getting here took fixing three real, compounding bugs in `train.py` (see comments in the file and
`backend/reports/evaluation-v*.json` for the debugging trail: earlier broken attempts scored as
badly as 54% CER):
1. `model.config.decoder_start_token_id` was set for training but never synced to
   `model.generation_config` (what `.generate()` actually reads) - the model trained on one start
   token and generated from another it had never seen.
2. The tokenizer auto-wraps every label as `[bos, ...tokens, eos]`, but `decoder_start_token_id`
   already takes the bos's role for this model - the extra bos silently shifted every label one
   position out of alignment.
3. This transformers version's automatic loss for `VisionEncoderDecoderModel` routes to
   `ForCausalLMLoss` (a decoder-only loss that re-shifts labels internally), double-misaligning
   labels that are already externally shifted. Verified empirically: feeding the model its own
   perfect greedy output back as "labels" reported built-in loss ~26 (near-random) when manual
   cross-entropy on the identical logits was ~0.02. `train.py` now computes loss manually.

Retrain (or adapt to your own handwriting once you have a labelled manifest - see
`backend/training/DATASET_PROTOCOL.md`) with:

```powershell
python backend\training\train.py --iam
python backend\training\train.py --manifest backend\data\my_notes_manifest.csv
python backend\training\evaluate.py --manifest backend\data\heldout_notes.csv
```

A manifest has two columns: `image,text`. Keep writers in the held-out manifest completely separate
from training. `train.py`'s defaults (low learning rate, few epochs) are gentle since this checkpoint
is already well fine-tuned - the evaluation report records CER and WER, use that measured result in
the college report rather than an unverified accuracy claim.
## Page OCR accuracy

On 30 handwritten IAM pages by writers never used for development, reading whole lines and
fixing punctuation spacing cut character error from 32.88% to **3.72%** and word error from
55.45% to **11.38%**. No page got worse. This covers clean scans of English prose only. HTML,
columns and shadowed photos remain weak. See the
[method, limits and next experiment](backend/training/FULL_PAGE_BENCHMARK.md#accuracy-pass-whole-lines-and-punctuation).

### Code (experimental)

Next to **Upload scan**, choose **Code (experimental)** for a page of code. It applies to one import and is
never chosen for you. Text is kept exactly as read, and a line that cannot be read stays empty in its place.
Check every line: on real handwritten code about a third of the characters were still wrong. See the
[evidence and limits](backend/training/FULL_PAGE_BENCHMARK.md#code-ocr-experiment).

## Earlier page OCR pilot

Measured the same 18 English IAM handwritten regions (18 writers, 149 annotated lines) before and after the layout change, on the same stock TrOCR small checkpoint and Windows CUDA runtime. Lower error is better.

| Page pipeline | Character error | Word error | Detected lines matched |
| --- | ---: | ---: | ---: |
| Previous detector | 44.77% | 65.27% | 47 / 149 |
| Conservative full-line detector with Paddle fallback | 36.24% | 60.54% | 68 / 149 |
| Annotated line crops (diagnostic only) | 8.53% | 42.05% | N/A |

The new path improved 4 pages; the other 14 used the original detector and had unchanged error counts. This small pilot excludes printed headers and does not measure whole mixed-layout pages, tilted scans, notebook photos, or the custom checkpoint. It is not a general accuracy guarantee. See [page benchmark instructions](backend/training/FULL_PAGE_BENCHMARK.md) to reproduce the evaluation with locally acquired and annotated data.
