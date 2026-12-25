# agentic-rag

Question answering over NASA technical reports and standards, with cited evidence, revision-aware
search and requirement checks. Built step by step, with each design choice tested by experiment.

**Status:** steps 1 to 4 are done.

- [Step 1: corpus check](docs/step-1-corpus-check.md)
- [Steps 2 and 3: evaluation and ingestion](docs/steps-2-3-evaluation-and-ingestion.md)
- [Step 4: keyword search with cited answers](docs/step-4-baseline.md)

## Rebuild the sample corpus

Needs [uv](https://docs.astral.sh/uv/) and about 5 GB of disk.

```bash
uv sync
uv run rag-corpus metadata                  # yearly NTRS metadata, about 220 MB
uv run rag-corpus manifest standards        # also: ntrs-modern, ntrs-scans, ntrs-verification
uv run rag-corpus download standards        # safe to stop and run again
uv run pytest
```

## Build the 1,000-document slice

```bash
uv run rag-corpus manifest ntrs-pairs
uv run rag-corpus manifest ntrs-mix --size 830
uv run rag-corpus download ntrs-pairs && uv run rag-corpus download ntrs-mix
uv run rag-ingest standards ntrs-pairs ntrs-mix                       # about two minutes
uv run rag-check-questions eval/questions-60.jsonl data/ingest/slice-1000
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
