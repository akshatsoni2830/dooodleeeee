# Doooodle

Turn scanned handwritten notes into editable text, on your own PC. Upload a photo or PDF, and
Doooodle finds the lines, reads them, and lets you correct the text next to the scan.

This is a **prerelease**. It reads clean English handwriting well, but it still makes mistakes, and
some kinds of page are read badly. Check important text against the scan. See
[how accurate it is](#how-accurate-it-is).

## Set up (Windows)

You need [Python 3.11](https://www.python.org/downloads/), [Node.js 20 or newer](https://nodejs.org/)
and a few GB of free disk space. Run these in PowerShell from the repo folder.

**1. Backend**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python backend\app.py
```

Installing takes several minutes. The API then runs on `http://localhost:5000`; keep this window open.
The first upload downloads the reading models (a few hundred MB) and is slow. After that, reading works
offline. The package versions are pinned on purpose: newer ones install but cannot read handwriting.

**2. Frontend**, in a second window:

```powershell
cd frontend
npm ci
npm run dev -- --hostname 127.0.0.1
```

Open `http://localhost:3000`.

**Optional, NVIDIA GPU only.** This makes reading faster but downloads about 3 GB more. This step was not
retested for the prerelease; everything works without it:

```powershell
pip install -r backend\requirements-gpu.txt
```

## Use it

- **Upload scan** takes an image or a PDF. If some pages of a PDF cannot be read, the good pages are
  imported and the failed page numbers are shown. A page that only looks blank is kept and labelled.
- **Edits save by themselves.** If a save fails, your text stays on screen with a **Retry** button.
- **Add missing line** puts in a line the reader missed, where it belongs. Text is kept exactly as
  typed, including indentation.
- **Needs review** lists pages that look blank, have no text or sit next to a failed PDF page, plus
  lines you flag as wrong. It does not judge whether other text is correct. Flags stay in your browser.
- **Code (experimental)**, next to Upload scan, reads a page of code. It applies to one import and is
  never chosen for you. A line it cannot read stays empty in its place.

## How accurate it is

Measured with real OCR on pages that were not used for development. Lower is better. Ways of counting
differ, so do not compare the rows with each other.

| Page | Characters wrong | Notes |
| --- | ---: | --- |
| Clean scans of English prose (30 IAM pages, 30 writers) | **3.7%** | 11.4% of words had a mistake |
| Real photos of handwritten Python, Code mode (40 pages) | **47%** | 19 of 507 lines exactly right |

- **Code mode is not reliable yet.** It is better than normal reading for code, but nearly half the
  characters on a whole page are still wrong. Real handwritten HTML has not been measured.
- **Also weak:** shadowed phone photos, two-column pages (the lines get mixed up), drawings and maths.
- **Sideways and upside-down pages** are turned before reading. If it is not clear which way is up, the
  page is left as it is. Your original file is never changed.
- **Lines that could not be read** are left empty in their place, for you to fill in or ignore. On a photo
  with a messy background, the reader can still make up a sentence that is not on the page.
- **Not measured:** your own handwriting. Results vary a lot between writers.
- Nothing is dropped to improve these numbers.

Method, limits and earlier results are in the
[full-page OCR benchmark](backend/training/FULL_PAGE_BENCHMARK.md). The [real-photo experiment report](backend/training/REAL_PHOTO_EXPERIMENTS.md) explains why newer experimental readers have not replaced the released default.

## Your data

- Notes are in `backend/data/`, and processed previews in `backend/uploads/`. Each upload is also kept
  unchanged in `backend/data/originals/`, which the API never serves. To back up or remove everything,
  copy or delete these two folders while the API is stopped.
- Starting this version adds two tables to an older database and changes no existing table. Make a
  copy first.
- Scans and notes are not uploaded anywhere. The page does load its fonts from Google Fonts.
- Run it only on your own PC. The API listens on loopback with debug mode off and accepts browser
  requests only from the local frontend at `http://localhost:3000` and `http://127.0.0.1:3000`.
  There is no login; do not expose these services to a network or the internet.
- If you intentionally run the frontend on a different local port, set
  `$env:DOOOODLE_EXTRA_FRONTEND_ORIGINS = "http://127.0.0.1:3001"` before starting the API,
  replacing the example with your exact frontend origin. For a different local API port, set
  `NEXT_PUBLIC_API_URL` in `frontend/.env.local` before restarting or rebuilding the frontend.

## Tests

All tests use synthetic files and throwaway databases. From the repo folder, with the backend
environment active:

```powershell
python -m unittest discover -b -s backend -t .
```

With the frontend running and Google Chrome installed, from `frontend`:

```powershell
npm test
```

These browser tests fake the API, so your notes are never touched. If the frontend is on another port,
first set it with `$env:APP_URL = "http://localhost:3100"`. If the frontend was built with a custom API URL,
use the same NEXT_PUBLIC_API_URL while running the tests.

## Handwriting model

Doooodle uses the pretrained `microsoft/trocr-small-handwritten` model. If you train your own, it is
loaded from `backend/models/trocr-custom/` instead. **No model weights are included in this repo.**

`backend/training/train.py` retrains it on the public IAM dataset or on your own labelled lines:

```powershell
python backend\training\train.py --iam
python backend\training\train.py --manifest C:\DoooodlePrivate\lines.csv
python backend\training\evaluate.py --manifest C:\DoooodlePrivate\heldout.csv
```

A manifest is a CSV with `image,text` columns, one line crop per row. Keep the writers in the held-out
file completely separate from training, and see the
[data protocol](backend/training/DATASET_PROTOCOL.md). An earlier retrain on IAM was recorded at 4.79%
character error on single line crops, against 6.33% for the pretrained model. Neither that model nor its
report is included, and it was not used for the results above. The comments in `train.py` explain three
training bugs that were fixed along the way.
