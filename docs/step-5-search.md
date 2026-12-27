# Step 5: search by meaning, hybrid search and reranking

> Scores on this page are from before the [review of the reference answers](reference-review.md), which corrected several and changed no decision.

**Kept:** BM25 and BGE-M3 embeddings each give 50 passages, reciprocal rank fusion (k = 60) merges
them, `bge-reranker-v2-m3` reorders the best 50, and the first 8 go to the model.

**Dropped:** Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B, weighted fusion, and reranking 100 deep.

## Effect on answers

Same questions, prompt, model settings and 8 passages as the step 4 baseline.

| 52 answerable questions | Keyword search | New search | Right passages given |
|---|---|---|---|
| Evidence found in the 8 passages | 52% | 77% | 100% |
| Gemini 3.5 Flash-Lite correct | 56% | 81% and 83% (two runs) | 92% |
| Qwen3 4B correct | 52% | 75% | 87% |

Gemini's gain is 26 points (mean of two runs), with a 95% interval from 13 to 39 (paired bootstrap).
Wrong answers stated as fact fell from 11 to 5 of 60, and it still declined all 8 questions that the
corpus cannot answer.

Qwen gains 23 points (interval 12 to 35), but it now declines only 3 of the 8 unanswerable questions,
down from 5. Better search brings passages that look closer to the question, and the small model
takes the bait: asked about detector H4RG-22555, it quotes a different detector's noise. Better search
alone does not make a weak model safe, which is the case for the answer checks in step 6.

| Gemini, by type | Keyword | New, run 1 | New, run 2 |
|---|---|---|---|
| Lookup (16) | 94% | 100% | 100% |
| Rewording (10) | 20% | 70% | 70% |
| Multi-document (10) | 20% | 60% | 60% |
| Revision (8) | 38% | 63% | 88% |
| Compliance (8) | 88% | 100% | 88% |

The two runs had identical passages, and five answers still changed. Differences of one or two
questions within a type mean nothing.

## Two test sets, because each has a weakness

- **Our 60 questions** (52 have evidence) match the real task, but there are few, so only large
  gaps count.
- **STELLA** has 1,000 NASA queries; here over 301,061 of its 2.4 million passages, with 300
  queries for the rerankers. Its queries reuse the wording of the passages, so keyword search
  already scores 0.928 and there is little left to win. The smaller passage set also makes it
  easier than the published benchmark, so these figures cannot be compared with the paper's.

## E2: which searches

nDCG@10, and evidence found in the first 50 on our questions:

| | Ours | Ours, found@50 | STELLA |
|---|---|---|---|
| BM25 | 0.372 | 75% | **0.928** |
| Qwen3-Embedding-0.6B | 0.354 | 72% | 0.782 |
| BGE-M3 | 0.450 | 88% | 0.774 |
| BM25 + Qwen3 (RRF) | 0.425 | 85% | 0.890 |
| BM25 + BGE-M3 (RRF) | **0.461** | 88% | 0.886 |
| All three (RRF) | 0.445 | 88% | 0.878 |

The sets disagree about hybrid search. On STELLA it is worse than BM25 alone (by 0.043, interval
0.030 to 0.056): RRF gives the weaker list an equal vote. On our questions it is better (by 0.089,
interval 0.028 to 0.153). The rule in the plan, "hybrid must beat the best single method", is met
over BM25 only on our questions, and against BGE-M3 alone the gain is small. Hybrid is kept because
of what happens after reranking (E5), where its loss on STELLA disappears.

BGE-M3 is ahead of Qwen3 on our questions and level with it on STELLA. It also embedded the corpus
2.8 times faster (563 s against 1,576 s). STELLA's paper ranks Qwen3 above BGE-M3, but that was the 8B
model, not the 0.6B one that fits here.

## E4: how to merge

| BM25 + BGE-M3 | Ours | STELLA |
|---|---|---|
| RRF, k = 0 / 10 / 60 / 100 | 0.449 / 0.474 / 0.461 / 0.461 | 0.908 / 0.898 / 0.886 / 0.885 |
| Weighted sum, 0.3 on meaning | 0.461 | 0.934 |
| Weighted sum, 0.4 on meaning | 0.461 | 0.931 |
| Weighted sum, 0.7 on meaning | 0.447 | 0.853 |

Without a reranker a weighted sum near 0.3 would be the better choice, as Bruch et al. report. After
reranking the two are equal on both sets, so RRF stays: it has nothing to tune.

## E5: reranking

Starting from BM25 + BGE-M3 (RRF):

| | Ours, nDCG@10 | Ours, found@8 | STELLA, nDCG@10 |
|---|---|---|---|
| No reranker | 0.461 | 58% | 0.895 |
| Qwen3-Reranker, top 20 | 0.480 | 62% | 0.950 |
| Qwen3-Reranker, top 50 | 0.477 | 64% | 0.955 |
| BGE reranker, top 20 | 0.507 | 71% | 0.948 |
| **BGE reranker, top 50** | **0.555** | **77%** | 0.947 |
| BGE reranker, top 100 | 0.555 | 77% | not run |

- Both rerankers help on STELLA by about 0.05, with intervals well above zero, and are level there.
- On our questions only the BGE reranker is clearly useful, and it scored pairs 3.5 times faster
  (12,918 pairs in 98 s against 343 s).
- Going from 50 to 100 changes nothing in the first 10.

**Is embedding search still needed once there is a reranker?** Yes, for rewording. A reranker can
only reorder what search found:

| Reranked top 50 from | Ours, found@8 | Rewording, nDCG@10 | STELLA, nDCG@10 |
|---|---|---|---|
| BM25 only | 67% | 0.099 | 0.946 |
| BGE-M3 only | 77% | 0.348 | 0.906 |
| Both | 77% | 0.316 | 0.947 |

Each single search fails on one of the two sets. Both together are never the worst.

## E3: exact or approximate vector search

BGE-M3 vectors of 1,024 numbers, 60 queries one at a time, on the 4-core cloud CPU:

| 71,786 chunks | Top 50 kept, against exact | P95 |
|---|---|---|
| Exact (FAISS flat) | 100% | 24 ms |
| HNSW, efSearch 50 | 92.1% | 0.4 ms |
| HNSW, efSearch 200 | 98.4% | 1.4 ms |
| HNSW, efSearch 400 | 99.3% | 2.7 ms |

Exact search stays for now: 24 ms is nothing beside reranking, and no recall is lost. Its cost grows
linearly. At one million vectors (the same ones repeated, since only the count affects the time)
it took 141 ms at P95, which passes the plan's limit of 100 ms. So HNSW becomes relevant at step 9,
and its recall must be measured again there, because recall falls as an index grows.

## Cost

- **GPU, once:** 9.4 minutes for 71,786 chunks with BGE-M3 on an RTX 4070 Laptop. In proportion,
  one million chunks would take a little over 2 hours.
- **Per question:** reranking 50 passages takes about 0.4 s on that GPU (measured in bulk) and
  about 18 s on the 4-core cloud CPU. The 5-second target therefore needs a GPU or a hosted reranker.

## Still wrong

- **Rewording-03, multi-document-01, -04, -07, -09 and rewording-06** fail in both Gemini runs
  because the evidence is missing from the 8 passages. Four are multi-document questions, where one
  query has to serve two facts. Splitting the question (step 7) is the planned fix.
- **Revision-01** was right with keyword search and is now wrong: one of the two revisions
  dropped out of the 8 passages. Nothing yet ensures that both sides of a comparison are shown.
- **Rewording-02** once gave both the old and the current water limit. Revision-aware search is
  step 8.

## Limits

- Reading in step 6 found four of Qwen's answers that the rules accept but that are wrong or
  contradict themselves. Its 75% is an upper bound, and 67% is closer.
- The setup was chosen on the same 60 questions that measure it, so 81% to 83% is somewhat
  optimistic. The locked test questions in the plan do not exist yet.
- Many setups were compared, and the best of many looks better than it is. Choices that only our
  questions support (BGE over Qwen) are the least certain.
- Questions were written by Claude, and Pallav has not reviewed them yet.
- Pinecone was not tested, because it needs an account and a key.

## Repeat it

```bash
uv sync --group neural
uv run rag-neural-job data/neural                 # writes the inputs, no GPU needed
cd data/neural && python neural.py .              # on a machine with a GPU, about 1.5 hours
uv run rag-experiments --embedder bge-m3 --save data/runs/ranking.json
uv run rag-answers --model <provider:model> --ranking data/runs/ranking.json --out data/runs/new.jsonl
RAG_VECTORS=data/neural/1-questions/out/bge-m3 uv run uvicorn agentic_rag.api:app
```
