# Step 4: the simple RAG baseline

> Scores on this page are from before the [review of the reference answers](reference-review.md), which corrected several and changed no decision.

One keyword search, one LLM call, checked citations. Every later part (vector search, reranking,
the agent loop) has to beat these numbers on the same 60 questions, or it is not worth its cost.

## How a question is answered

1. BM25 (k1 0.9, b 0.4) ranks all 71,786 chunks. The searchable text of a chunk is its document
   name, its section path and its text. For a standard, the name includes number and revision.
2. The best 8 chunks go to the model as numbered passages.
3. The model returns JSON with four fields: `citations`, `answer`, `answered`, `verdict`.
4. Code checks the citations. A number that matches no passage is dropped and counted. An answer
   without one valid citation is marked `supported: false`.

Choices worth defending:

- **Citations come before the answer in the schema.** Models write fields in order, so the answer
  is written after the sources are chosen. This has not been tested against the other order.
- **"Not in the documents" is a field, not a phrase.** Software can act on it and it can be scored.
- **No revision filter yet.** Old and current revisions compete equally, so that step 5 onwards
  can measure what handling them is worth.
- **Passages are called data in the prompt.** They come from public PDFs, and a PDF can contain text
  written as an instruction. This is a mitigation, not a guarantee.

## Swappable providers

All code outside `src/agentic_rag/llm` calls `generate(system, user, schema)`. A model is named
`provider:model`.

| Provider | Adapter | Key |
|---|---|---|
| `anthropic` | official SDK | `ANTHROPIC_API_KEY` |
| `openai`, `gemini`, `groq` | OpenAI chat format | `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY` |
| `ollama`, `local` (llama.cpp, vLLM) | OpenAI chat format | none |

Two adapters instead of one, because Claude's own API has features that the shared format does not
carry, such as an effort level and falling back to another Claude model when one declines a request.
That fallback is on; the reply records which model answered. Claude Opus 5.6 requires 30-day data
retention at Anthropic, which is fine for public NASA text and would matter for company documents.

Both adapters ask the provider to enforce the JSON schema, then validate the result again. Rate
limits, timeouts and server errors are retried twice; a bad key or a cut-off answer is not.

So far only the local model has answered real questions. The Claude adapter is tested against
simulated responses only, because no Claude key is available.

## How answers are scored

By rules, not by another LLM, because an LLM judge would itself have to be validated first.

- **Evidence found / cited:** is the passage holding the evidence quote among those given / cited?
- **Facts right:** each question lists the values or names that a right answer must contain. They
  were written before any model answered. One was changed after a trial run: compliance-07 now needs
  only the word "requirement", because the first list of wordings rejected a right answer.
- **Correct:** answered, facts right, and for compliance the right verdict. For the 8 questions
  with no answer in the corpus, correct means declining.

The facts check misses a wrong statement that stands next to the right value, so all answers were
also read by Claude; differences are listed below. Pallav has not reviewed the questions yet.

## Results

60 questions, 1,000 documents, 8 passages, one run per model. "Right passages" hands the model
exactly the passages that hold the evidence, so it measures the model without search.

| | Qwen3 4B (4-bit, on CPU) | Gemini 3.5 Flash-Lite |
|---|---|---|
| Correct with the right passages (52) | 87% | 92% |
| **Correct with keyword search (52 answerable)** | **52%** | **56%** |
| Correct when search found all the evidence (23) | 83% | 100% |
| Declined when the corpus has no answer (8) | 5 | 8 |
| Compliance verdict right, keyword search (8) | 4 | 7 |
| Wrong but stated as an answer (of 60) | 23 | 11 |
| Median time per question | 69 s | 1.2 s |

Over all 60 questions the difference between the models is 8 points, with a 95% interval from -2 to
18 (paired bootstrap). So this set cannot show that one is better overall. The gap in declining and
in wrong answers is large, but rests on few questions.

Search alone (BM25), share of the evidence found:

| Questions | in 5 | in 8 | in 20 | in 50 |
|---|---|---|---|---|
| Lookup (16) | 69% | 94% | 100% | 100% |
| Rewording (10) | 0% | 0% | 10% | 20% |
| Multi-document (10) | 35% | 35% | 40% | 67% |
| Revision (8) | 19% | 38% | 75% | 81% |
| Compliance (8) | 56% | 69% | 88% | 100% |
| All (52) | 39% | 52% | 65% | 75% |

nDCG@10 is 0.372 and MRR@10 is 0.335.

### What this says

1. **Search is the bottleneck, not the model.** The same model drops from 87% to 52%, or from 92% to
   56%, when it has to rely on keyword search.
2. **Rewording needs search by meaning.** Keyword search finds nothing in the first 8 when the
   question avoids the document's words. This is the case for embeddings in step 5.
3. **Reranking has room.** For revision and compliance questions the evidence is often between
   rank 9 and 20, where a reranker can lift it.
4. **Multi-document questions need more than one search.** Even 50 passages hold only two thirds of
   the evidence. This is the case for splitting a question, which the agent loop does later.
5. **A small model states wrong things.** For "What does Revision D of NASA-STD-5019 say", a revision
   that does not exist, Qwen described another revision. It also passed StangSat on conducted
   emissions using a radiated emissions test. Valid citations did not prevent either.

### Limits of these numbers

- With 52 questions, a score near 50% has a 95% margin of about 14 points.
- Reading every keyword-search answer from Qwen found two that the rules pass but are wrong:
  rewording-04 names the topic and answers nothing, and multi-document-05 contradicts itself. That
  makes 25 of 52 (48%), not 27. In the other direction, Gemini's multi-document-04 with the right
  passages is right but fails, because the degree sign came out garbled.
- Rewording-05 is a loose pass for both models: they say ice is possible without the report's
  reason.
- "Evidence found" is a lower bound. Some answers were right from a passage that the question set
  does not list, such as another revision of the same standard.
- Two more fact lists were loosened after reading Gemini's answers (rewording-03, compliance-08),
  and all four runs were scored again with the same lists. Gemini gained three answers across its
  two runs and Qwen gained none, so this choice slightly favours Gemini.
- Times are not comparable: one is a shared 4-core CPU, the other a hosted service.
- Gemini runs without a fixed seed, so a repeat can differ. Larger Gemini models were not scored,
  because the free tier allows 20 requests a day.

All answers are in `eval/results/step-4/`. The Gemini run needed request pacing and longer retries,
which are in a separate pull request.

## Run it

```bash
make corpus      # download and parse the 1,000 documents
make up          # API and local model in Docker, on http://localhost:8000
curl localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What outgassing limit for CVCM does NASA-STD-6016 set?"}'
make baseline    # score the 60 questions; MODEL=gemini:<model> for another provider
```

The API image was built and answered a question here. The model server's image could not be
downloaded in the cloud workspace, so `make up` as a whole has not been run; the same server was
run directly instead.
