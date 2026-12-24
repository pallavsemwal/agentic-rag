# Step 1: corpus check

24 December 2026. **Result: the NASA corpus is usable. Continue to step 2.**

| Check | Target | Result |
| --- | --- | --- |
| Downloads | at least 90% | 766 of 775 files (98.8%) |
| Reports from 2000 onward to choose from | 20,000 | 57,054 pass the type, rights and export filters |
| Real reports with a requirement and a result | at least 10 | at least 19 |
| Standards with an older revision online | count them | 34 of 85, 25 of them NASA-STD documents |

## Text quality, without OCR

The screen marks a file as readable when fewer than half its pages lack text and fewer than 15% of
its words are unknown. "Unknown" means absent from a vocabulary built from the standards and newer
reports, so names, equations and foreign text also count against a file. It is a rough filter, not
an accuracy measurement: one flagged 1975 page I compared by eye read correctly.

| Sample | Files | Pass the screen | Files with table captions |
| --- | --- | --- | --- |
| Standards | 174 | 164 | 124 |
| Reports, 2000 onward | 193 | 177 | 100 |
| Reports, before 2000 | 200 | 162 | 81 |

Table text extracts, but the row and column structure is lost. That is the case for testing Docling
in experiment E1. **Docling itself was not tested here.**

## Requirement and result pairs

Nineteen reports state a limit and compare a result with it:

- Nine infrared detector reports with the same four numeric limits. They are near copies of each
  other, so they count as one kind of evidence.
- Seven radiation tests of electronic parts, judged against datasheet limits.
- A radar wind profiler acceptance test, an electromagnetic test and a fracture control report.

At least five include a failure. The wind profiler, for example, had to resolve 300 m and
achieved 330 m.

**The limits mostly come from part datasheets or project specifications, not NASA standards.** The
fracture control report is the only one of the 19 checked mainly against NASA standards. Real pairs
therefore test extraction and comparison. Checks against NASA standards must rely on synthetic reports
and revision checks.

The candidates were found by scoring titles and abstracts, then reading passages from the best ones.
The full collection probably holds more: 73 titles look like radiation tests of parts.

## Problems found, and what the code does

| Problem | Handling |
| --- | --- |
| The distribution date can be decades after publication (a 1965 paper shows 2019) | Use the publication date |
| Eight failed reports; the three I looked up are Word or Excel files with no PDF | Left as failed; about 4% of the 2000-onward sample |
| One standard is hosted on another NASA site | Left out |
| A few reports are huge (up to 5,454 pages) | Cap at 300 pages; not yet in the code |

## Size of the full corpus

The sample over-represents long reports, so these figures are reweighted to the real mix of report
types and assume the 300-page cap. They are estimates.

| For 20,000 reports | Estimate |
| --- | --- |
| Disk | 60 GB |
| Pages | 440,000 |
| Download time at the API limit | 10 hours |
| Docling at 4.2 pages/s (published RTX 5070 figure) | 29 hours |
| Chunks of 400 tokens | 560,000, or 2.3 GB of 1,024-dimension vectors |
