# agentic-rag

Question answering over NASA technical reports and standards, with cited evidence, revision-aware
search and requirement checks. Built step by step, with each design choice tested by experiment.

**Status:** steps 1 to 8 are done.

- [Step 1: corpus check](docs/step-1-corpus-check.md)
- [Steps 2 and 3: evaluation and ingestion](docs/steps-2-3-evaluation-and-ingestion.md)
- [Step 4: keyword search with cited answers](docs/step-4-baseline.md)
- [Step 5: search by meaning, hybrid search and reranking](docs/step-5-search.md)
- [Step 6: checking answers against their sources](docs/step-6-checked-answers.md)
- [Step 7: an agent that splits questions and searches again](docs/step-7-agent.md), with [a diagram of the loop](docs/agent-diagram/index.html)
- [Step 8: document revisions and compliance checks](docs/step-8-revisions-and-compliance.md)
- [Step 9: size and cost of 10,000 documents](docs/step-9-size-and-cost.md)
- [Document summaries and cross-references](docs/summaries-and-references.md)
- [Review of the reference answers](docs/reference-review.md)

## Rebuild the sample corpus

Needs [uv](https://docs.astral.sh/uv/) and about 5 GB of disk.

```bash
uv sync
uv run rag-corpus metadata                  # yearly NTRS metadata, about 220 MB
uv run rag-corpus manifest standards        # also: ntrs-modern, ntrs-scans, ntrs-verification
uv run rag-corpus download standards        # safe to stop and run again
uv run pytest
```

## Debug it in the browser

`rag-debug` opens a page on your computer that shows every stage of a question: the search terms,
each passage with its score, the exact prompt, every model attempt, the answer, timing and tokens.
For the test questions it also says whether search or the model caused a wrong answer. It listens
on this computer only.

1. Get the parsed documents: unpack `slice-1000.tar.gz` into `data/ingest/`, or build them as below.
2. Copy `.env.example` to `.env` and add a key for one provider. Search works without a key.
3. Run `uv run rag-debug`. On Windows, double-click `start-debugger.cmd`, which also does the
   unpacking if the file is in your Downloads folder.

Results in `data/runs/` and `eval/results/` appear under Test questions.

## Build the 1,000-document slice

```bash
uv run rag-corpus manifest ntrs-pairs
uv run rag-corpus manifest ntrs-mix --size 830
uv run rag-corpus download ntrs-pairs && uv run rag-corpus download ntrs-mix
uv run rag-ingest standards ntrs-pairs ntrs-mix                       # about two minutes
uv run rag-check-questions eval/questions-60.jsonl data/ingest/slice-1000
uv run rag-references                                                 # which document cites which
```

## Ask a question

`make up` starts the API and a local Qwen3 4B in Docker. Any provider works through one setting, for
example `RAG_MODEL=gemini:<model>` with `GEMINI_API_KEY`. See
[step 4](docs/step-4-baseline.md) for the providers and the baseline scores.

Downloads land in `data/`, which is not committed. The exact files used in step 1, with checksums,
are listed in `manifests/step-1/` and `manifests/slice-1000/`. The downloader pauses when NASA's API says its limit
(500 requests per 15 minutes) is nearly used.

Data provided by the NASA Scientific and Technical Information Program and the NASA Technical
Standards System. Records flagged for copyright or export control are filtered out.
