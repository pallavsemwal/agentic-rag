# Steps 2 and 3: evaluation and ingestion

## Search metrics and BM25

Recall, precision, MRR and nDCG match `pytrec_eval`, and the BM25 index matches `bm25s`.
Differences between systems are tested with a paired bootstrap that can resample by group,
because STELLA has two questions per passage.

| Benchmark | Passages | Our BM25 nDCG@10 | Published BM25 |
|---|---|---|---|
| SciFact | 5,183 | 0.680 | 0.665 |
| STELLA (NASA), English | 2,405,044 | 0.859 | 0.659 |
| STELLA, one-in-eight subset | 301,061 | 0.928 | none |

SciFact agrees, so the harness is sound. The STELLA gap comes from word splitting. On the same
passages, splitting only at spaces scores 0.643, and splitting at punctuation scores 0.858. The
paper does not describe its setup, so that explanation is an inference.

Two consequences: experiments use the full STELLA set, because the subset leaves almost no room to
improve, and BM25 is a much harder baseline than the paper suggests.

## Ingestion

The slice has 1,000 documents: 174 standards (every revision), 19 test reports that state a limit
and a result, and 807 reports drawn at random. `rag-ingest` turned them into chunks with no failures.

| Measure | Value |
|---|---|
| Pages read | 33,986, at 378 pages/s on 4 CPU cores |
| Text chunks | 60,289 (median 275 estimated tokens, limit 400) |
| Table chunks | 2,876 |
| Figure chunks | 8,621; the drawing's outline was found for 5,622 of 8,634 figures |
| Unreadable pages | 1,338 (4%), in 204 documents |
| Standards with a linked earlier or later revision | 120 of 174 |
| Duplicates removed | 1 |

**Parser choice.** Docling ran at 0.4 to 0.7 pages/s on this machine, about 600 times slower than
the pdfium parser written here. On 8 table pages from 6 documents, the fast parser kept every number
that Docling kept, but it lost which column a number belongs to. Docling kept the columns on most
of them and could not work out the largest table. All 1,000 documents therefore use the fast parser,
and experiment E1 measures whether Docling's tables improve answers.

**Duplicates.** Word overlap alone is unsafe here. Reports on different WFIRST detectors share up to
98% of their wording and differ in their results. The rule also compares the numbers, where those
pairs agree by 61% at most, and never merges two revisions of a standard.

**Token counts** are estimated without a tokenizer. Against Qwen3-Embedding's tokenizer, totals are
3% high for text and 15% low for tables.

## Checked by reading

50 parsed documents were read in outline with sample chunks. That led to fixes for repeated page
headers, contents pages, chart labels read as headings, bold column titles that split tables, words
hyphenated at line ends, fonts with no letter mapping, Symbol-font characters, and reseller stamps
that carried a buyer's name. Those fixes were made during the reading, so this was not a blind score.

Known weak spots:

- 1,338 pages need OCR, and 13 of the 807 random reports have no readable text at all.
- Two-column abstracts and NASA Tech Briefs pages can mix neighbouring articles.
- Old scans with poor built-in text give some nonsense headings.
- About 10% of text chunks are under 48 tokens. E1 tests merging them.

## First 60 questions

`eval/questions-60.jsonl` holds 16 lookups (8 from tables), 10 in different wording, 10 over several
documents, 8 on revisions and conflicts, 8 compliance checks and 8 that cannot be answered. Evidence
is a document, page and quote, so it survives changes in chunking. `rag-check-questions` confirms
every quote is on its page. The questions were written by Claude and still need a human review.

A quick BM25 trial, not the baseline, shows why the later steps matter:

| Question type | Evidence found in the top 10 |
|---|---|
| Lookup | 75% |
| Compliance | 69% |
| Several documents | 40% |
| Revision | 19% |
| Different wording | 10% |

With 8 to 16 questions per type, these figures are rough.

## Size of the full corpus

Random reports average 21 pages and 50 chunks. For 20,000 reports that is about 1 million chunks,
not the 560,000 estimated in step 1, and about 50 GB of PDFs.
