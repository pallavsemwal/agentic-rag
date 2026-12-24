# agentic-rag

Question answering over NASA technical reports and standards, with cited evidence, revision-aware
search and requirement checks. Built step by step, with each design choice tested by experiment.

**Status:** step 1 (corpus check) is done. See [docs/step-1-corpus-check.md](docs/step-1-corpus-check.md).

## Rebuild the sample corpus

Needs [uv](https://docs.astral.sh/uv/) and about 5 GB of disk.

```bash
uv sync
uv run rag-corpus metadata                  # yearly NTRS metadata, about 220 MB
uv run rag-corpus manifest standards        # also: ntrs-modern, ntrs-scans, ntrs-verification
uv run rag-corpus download standards        # safe to stop and run again
uv run pytest
```

Downloads land in `data/`, which is not committed. The exact files used in step 1, with checksums,
are listed in `manifests/step-1/`. The downloader pauses when NASA's API says its limit
(500 requests per 15 minutes) is nearly used.

Data provided by the NASA Scientific and Technical Information Program and the NASA Technical
Standards System. Records flagged for copyright or export control are filtered out.
