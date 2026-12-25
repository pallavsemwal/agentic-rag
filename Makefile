MODEL ?= local:qwen3-4b
MODEL_FILE = data/models/Qwen3-4B-Q4_0.gguf

.PHONY: corpus baseline up test
corpus:            ## download the 1,000 documents and parse them
	uv run rag-corpus metadata
	for s in standards ntrs-pairs; do uv run rag-corpus manifest $$s && uv run rag-corpus download $$s || exit 1; done
	uv run rag-corpus manifest ntrs-mix --size 830 && uv run rag-corpus download ntrs-mix
	uv run rag-ingest standards ntrs-pairs ntrs-mix

$(MODEL_FILE):
	mkdir -p data/models
	curl -fL -o $@.part https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_0.gguf && mv $@.part $@

up: $(MODEL_FILE)  ## the API on http://localhost:8000 with the local model
	docker compose --profile local up --build --wait

baseline:          ## score the 60 questions; needs a running model or a provider key
	uv run rag-answers --model $(MODEL) --perfect-search --out data/runs/baseline-perfect.jsonl
	uv run rag-answers --model $(MODEL) --out data/runs/baseline-bm25.jsonl

test:
	uv run ruff check . && uv run pytest -q
