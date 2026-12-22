# Real-photo OCR investigation (December 22, 2026)

This is an experiment log, **not** an accuracy claim for the released application. The released default path remains the verified local-first Preview 2. The newer reader and column algorithm were evaluated locally and were not promoted.

## Question

Can input normalization and reading-order reconstruction improve transcription of photographed handwriting while avoiding invented text and preserving list item–amount relationships?

## Evaluation

- Compared the released safe reader, a shadow-leveling / guarded-recognition experiment ("level"), and the same experiment with a revised column detector.
- Froze code, image hashes, reference transcriptions and measurement scripts before inference. The final freeze covered 61 files.
- Evaluated 14 previously unseen photographs from the [GoodNotes Handwritten Keyphrase (GNHK) dataset](https://github.com/GoodNotes/GNHK-dataset) (CC BY 4.0); reference transcriptions were checked against the images. These pages were separate from earlier development pages; writer-disjointness has not been established.
- Evaluated 18 newly generated printed-page fixtures (letters, exams, reports, prices, articles, news), including simulated photo conditions. They are synthetic, not evidence of real-world printed-document performance.
- Used the actual image-import API with an isolated test database. CER and WER are character and word edit error rates; lower is better. Multi-column errors can include large reading-order errors.

## Results

| Test group | Safe default CER | Level CER | Level + columns CER |
| --- | ---: | ---: | ---: |
| 14 photographed handwriting pages | 52.74% | 40.45% | 40.45% |
| 18 synthetic printed pages | 27.23% | 15.89% | 12.84% |

On handwritten photos, the newer reader reduced invented-character rate from 8.87% to 6.19% and improved WER from 78.82% to 67.44%, but missed slightly more reference lines (100 to 102 of 282). The later column adjustment gave **no additional improvement on the 14 new handwriting pages**.

For synthetic printed pages, the column version improved WER from 26.17% to 22.65% relative to level, and reduced false line joins from 54 to 44. Median import time rose from 15.8 to 19.9 seconds. The printed-column CER improvement was uncertain across pages (page-bootstrap interval for the change: −8.04 to +0.00 percentage points).

A separate second-reader trial improved the numeric result on some pages but harmed five of 18 numeric changes; we did not enable automatic numeric replacement.

## Decision

Keep Preview 2's verified default unchanged. The experimental readers are promising but not robust enough for automatic promotion, especially for handwritten amounts and difficult camera images. Prioritize stronger recognition and explicit human correction rather than claiming universal accuracy.

The public [baseline benchmark harness](FULL_PAGE_BENCHMARK.md) describes the reproducible evaluation approach. Exact experiment implementation and fixture manifests for these newer trials remain local, so the results above are an aggregate research record, not an independently reproducible public release benchmark.
