# Document summaries and cross-references

Two additions for working with single documents: a checked summary of one document, and links between
documents that cite each other. Neither changes how questions are searched or answered.

| What | API | Debugging page |
|---|---|---|
| Find a document | `GET /documents?q=fracture control` | Documents |
| Summarise one document | `POST /documents/{id}/summary` | "Summarize this document" |
| What it cites, and what cites it | `GET /documents/{id}/references` | "References" on each document |
| Who cites a document we may not hold | `GET /references?number=MIL-STD-461` | |
| Summarise a topic over several documents | `POST /summarize` (built in [step 6](step-6-checked-answers.md)) | |

## Cross-references

`rag-references` reads the finished `documents.jsonl` and `chunks.jsonl` and writes
`references.jsonl`. No document is parsed again and no model is called. It takes about 20 seconds for
1,000 documents. It finds document numbers by pattern, writes each in one spelling, and links it if
the document is in the collection:

- **Standards** link by number to the cited revision, or to the current one if none is named. The
  link says whether the cited revision is current, superseded, or not in the collection.
- **Reports** link by NASA report number, AIAA paper number, record number, or full title. The numbers
  come from NASA's yearly metadata (`rag-corpus metadata`).
- **Everything else** (NPR, MIL, ASTM, ISO and so on) is kept without a link, so that one can still
  ask who cites it.

### Result on the 1,000 documents

8,385 citations, of which 627 link to a document in the collection: 613 by standard number, 10 by
title, 2 by AIAA number and 2 by NASA report number. 160 documents have at least one link, and 23 of
those are reports. **Links between reports are rare here because 1,000 random reports seldom cite each
other.** More should appear with 10,000 documents, but that is not measured yet.

- 15 current standards cite 18 revisions that have since been superseded. This is useful for
  compliance work: a requirement may point to an outdated limit.
- The most cited NASA documents that we do not hold are procedural requirements: NPR 7120.5 is cited
  by 100 documents, NPR 8715.3 by 40 and NPR 7123.1 by 28.

### Checks

- **Missed links.** A second, cruder search for the numbers of all standards in the collection found
  531 document pairs. The first version missed 3 of them, all written "NASA Standard 2821". They are
  fixed, so 0 are missing. This covers numbers of standards only, not reports.
- **Wrong links.** Claude read all links by title and by report or AIAA number, all 47 to a superseded
  or missing revision, and 26 random links by standard number. This turned up two kinds of error, now
  fixed. Titles were matched in lists of abbreviations, or behind the number of another document with
  the same title (43 of the first 53 title links were removed). One AIAA number was mistyped at the
  source, so words of the title must now stand near it.
- "NASA-STD-3001" without a volume links to both volumes, because the text does not say which.

## Summary of one document

    pick   -> up to 12,000 tokens: the opening, the document's own summary and conclusions,
              then the first passage of every section, and so on
    write  -> one call returns labelled points (about, method, result, requirement, limit)
    check  -> points without a valid citation or with numbers that are not in the cited passages go
    review -> a second call compares every point with its passages, and unsupported ones go

658 of 986 documents fit in 12,000 tokens and are read whole. For the others the answer says how many
passages were read. Removed points are returned with the reason.

**Summaries are written on request and then kept** in `document-summaries.jsonl` in the slice folder.
Writing them for 10,000 documents up front would take 20,000 calls. The free Gemini tier has given us about
790 in a day, so that is weeks of quota for documents that nobody may open.

### Does cutting a long document hurt?

`rag-document-summaries` wrote both versions for 19 random documents of 18,000 to 200,000 tokens, 14
reports and 5 standards, with Gemini 3.5 Flash-Lite. For the reports, the passages that hold the
abstract were removed first. A model then listed the main statements of the abstract and said which
of them each summary conveys.

| | Whole document | 12,000 tokens |
|---|---|---|
| Points kept | 101 | 97 |
| Points removed by the checks | 13 | 4 |
| Abstract statements conveyed | 24 of 52 | 21 of 52 |
| Partly conveyed | 2 | 6 |
| Tokens in for each document, both calls | 53,528 | 16,909 |
| Model time for each document | 3.4 s | 2.9 s |

**The cut version is the default.** It costs a third of the tokens for nearly the same coverage, and
it also fits smaller models. A difference of 3 statements in 52 is too small to rank the two.

**Both miss about half of what the authors put in their abstract.** So a summary helps to decide
whether to open a document, but does not replace reading it. For the reports it is worth reading
NASA's own abstract as well.

Claude read 20 random points of the cut version against their passages. 18 are fully supported and 2
overstate: one calls an agreement "within acceptable tolerances" where the source adds "in the
absence of test data", and one turns a "should" into a "must".

### Limits

- One run, one model. Flash-Lite wrote, reviewed and judged, so it may miss its own mistakes. The
  first version of the judge marked clear matches as missing. It was replaced by one that has to
  quote the matching words, and only the second result is given here.
- The review removed few points (2 of 101) and let both overstated ones through.
- Two documents were used to write the prompt. They are not among the 19.

## Repeat it

```bash
uv run rag-corpus metadata        # report numbers and abstracts, about 220 MB
uv run rag-references             # add --slice for another collection
uv run rag-document-summaries --model gemini:gemini-3.5-flash-lite \
    --out eval/results/document-summaries/gemini-flash-lite.jsonl
```

With an existing `--out`, finished documents are skipped, and `--judge-again` repeats only the
judging.
