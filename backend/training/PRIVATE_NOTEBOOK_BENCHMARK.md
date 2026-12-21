# Test OCR on your own notebook (Windows)

Measure how well Doooodle reads your handwriting, using photos and text that stay
on your PC. Run the commands in PowerShell from the repo folder, with the
[backend environment](../../README.md#run) active.

## 1. Make a private folder

Use a folder outside this repo and outside OneDrive or any other synced folder:

```powershell
New-Item -ItemType Directory "C:\DoooodlePrivate\pages"
```

The checker refuses folders inside a Git repository, so your notes cannot be
committed by accident.

## 2. Add photos and type the text

Start with about 10 pages. For each page, put two files with the same name directly
in that folder:

```text
page1.jpg    the photo (JPG or PNG, whole page)
page1.txt    what the page says, typed by you
```

- Type from the photo **before** looking at Doooodle's result. Never paste OCR output,
  even corrected: it hides the mistakes you want to measure.
- Type exactly what is written, in reading order, including spelling mistakes.
  Capitals and punctuation count. Leave out crossed-out words.
- In Notepad, save with **Encoding: UTF-8**.
- If a page really is blank, type only `[blank]`. An empty file is treated as a mistake.
- Leave out pages with words you cannot read yourself.

## 3. Check the files

```powershell
python -m backend.training.prepare_notebook "C:\DoooodlePrivate\pages"
```

It lists everything that needs fixing, such as missing, duplicate or damaged files. When
all pages are fine, it writes `manifest.jsonl` in the same folder and prints a dataset
version. The same photos and text always give the same version. It works offline, never
runs OCR and never changes your photos or text. Run it again after any change.

## 4. Measure

```powershell
python -m backend.training.evaluate_pages --manifest "C:\DoooodlePrivate\pages\manifest.jsonl" | Out-File -Encoding utf8 "C:\DoooodlePrivate\pages\baseline.json"
```

This runs OCR on your PC and uploads nothing. If the OCR models are not on your PC yet,
they are downloaded first. In the report, `cer` and `wer` are the share of wrong
characters and words, so lower is better. It shows page ids instead of your text; look an
id up in `manifest.jsonl` to find its photo. Write down the dataset version and the repo
commit with each result.

## Keep it private and honest

- `manifest.jsonl` contains everything you typed. Do not share it or copy it into the repo.
- The result describes your handwriting and these pages only, not Doooodle in general.
- Do not train on these pages, or the score stops meaning anything.
- To remove everything, delete the folder.

For scoring rules and other datasets, see [Full-page OCR benchmark](FULL_PAGE_BENCHMARK.md).
To check this tool on synthetic files, run `python -m unittest backend.test_prepare_notebook`.
