# Step 9: search on 10,000 documents

The same search (BM25 + BGE-M3, RRF, bge-reranker-v2-m3 over 50 candidates, best 8 kept) on the same
150 questions, in the 1,200-document test index and in the 10,000-document index. No language model
was involved, so this says whether the source is found, not whether the answer is right.

| | 1,200 documents | 10,000 documents | 10,000, 100 candidates |
|---|---|---|---|
| Passages | 80,131 | 542,410 | 542,410 |
| All source pages in the best 8 (128 answerable questions) | 113 | 106 | 106 |
| of these, reworded in everyday language (31) | 25 | 21 | 19 |
| all other types (97) | 88 | 85 | 87 |
| Source passages that reach the reranker (161) | 150 | 141 | 152 |
| Median time per question, 4 CPU cores | 11.3 s | 11.0 s | 21.3 s |
| Peak memory, models included | 7.5 GB | 10.5 GB | 10.9 GB |

## What it shows

- **More documents cost some quality.** Seven questions lost a source page and none gained one
  (sign test, p = 0.016). Four of the seven are everyday-worded questions from the 60 unseen ones.
- **Questions that name the thing they ask about are unaffected**: all 45 lookup questions are still
  found.
- **Search time does not grow noticeably.** BM25 takes 7 ms and exact vector search 60 ms at 542,410
  passages. The reranker takes 98% of the time and always reads 50 passages. An approximate vector
  index would save nothing that can be felt here.
- **Memory is the real cost of scale**: 3 GB more. 16 GB is enough; Pallav's PC, often with 2 to 3 GB
  free, is not.
- **More candidates are not the fix.** With 100 instead of 50, eleven more source passages reach the
  reranker, but it ranks others above them: two questions are won, two everyday-worded ones are lost,
  and the time doubles. Kept at 50.
- **Unanswerable questions stay unanswerable.** Claude read the new passages among the best 8 for all
  22, and none holds the answer. Some traps are more tempting now: asked for the NASA-300M thruster at
  100 kW, search returns a different thruster that did run at 100 kW.

## Limits

- "Found" means the page noted with the question. Another report can hold the same answer, which counts
  as a miss here, and more often in a larger index.
- One search with the question as asked. The agent splits questions and searches a second time, so its
  loss may be smaller. That needs a language model and is not measured yet.
- The questions were written from documents of the small index.
- The timing of the small index was taken while another job ran part of the time.

## Files

Per-question results and the two scripts are in `eval/results/step-9/`. Vectors are in 16-bit; a random
sample of 12 agrees with vectors computed fresh (cosine at least 0.9998), and all 542,410 have length 1.
