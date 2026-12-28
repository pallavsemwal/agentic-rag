# Step 7: an agent that splits questions and searches again

> Scores on this page are from before the [review of the reference answers](reference-review.md), which corrected several and changed no decision.

**Result, by our automatic rules:** with question splitting and one retry, the system handles 90%
of the 60 test questions correctly, against 78% for one fixed search. It does this by showing more
right answers. It does not show fewer wrong ones. It needs about 40% more input tokens per question.

| Part | Decision | Why |
|---|---|---|
| Splitting a question into searches | **Keep** | Alone, its gain could be chance. Before a retry it adds 5 successes in 120 and lowers the cost of each |
| One new search when an answer fails its checks | **Keep** | Adds 10 successes in 120, with or without splitting |
| A second new search | **Drop** | One more success in 120 for 20% more input tokens |
| Simply giving the model more passages | **Drop** | No gain for 70% more input tokens |

"Handled correctly" means that a right answer was shown, or that a question without an answer in the
corpus was not answered. Our rules decide what is right. The first round of hand labels did **not**
confirm those rules. In a second round, marked by Claude at Pallav's request, they held on 26 of 30
answers, but Claude also built them (step 6). So trust the comparison between setups more than the levels.

## What was built

```
question -> plan -> search -> answer -> check -> done
                      ^                   |
                      +---- rewrite <-----+   only if a check failed
```

- **Plan.** The model returns one query, or up to three if the question is about several items. One
  query means that the question takes the fixed path, so the planner is also the router. The
  original question is always searched as well, in case the split loses something.
- **Check.** The checks of step 6: a second reading, named items, numbers. A declined answer counts
  as a failure too.
- **Rewrite.** The model sees the question, the failed answer, the problem and the headings found so
  far, and writes one or two new queries. New passages are added to those already found.
- **Limits.** No query runs twice, and there is no retry without a new query. If the planner fails,
  the question is answered without it.

The model can only choose search queries. It has no other tool, so an instruction hidden in a document
cannot make it act. The loop is a LangGraph state graph with typed state (`src/agentic_rag/agent/`).

## The experiment

All setups answered the same 60 questions twice with Gemini 3.5 Flash-Lite, hybrid search and the
reranker. Setups share a reply whenever they send the same request, so they differ only where the agent
does something different. The second run asked everything again.

| Setup | Handled correctly, run 1 / 2 | Wrong answers shown, 1 / 2 | Input tokens | Time, median / P95 | Cost per 1,000 successes |
|---|---|---|---|---|---|
| Fixed: one search, 8 passages | 45 / 48 | 3 / 4 | 4,640 | 1.8 / 2.1 s | $2.30 |
| Fixed with 14 passages | 45 / 45 | 6 / 4 | 7,870 | 1.8 / 2.1 s | $3.70 |
| Splitting only | 49 / 49 | 4 / 4 | 4,910 | 2.4 / 3.6 s | $2.40 |
| Up to two retries only | 53 / 53 | 4 / 5 | 8,580 | 1.9 / 6.7 s | $3.60 |
| Splitting and up to two retries | 55 / 54 | 4 / 4 | 7,820 | 2.6 / 6.4 s | $3.30 |
| **Splitting and one retry (kept)** | **55 / 53** | 4 / 4 | 6,540 | 2.6 / 5.4 s | $2.80 |

Time is the measured model time plus an assumed 0.4 s per search, the speed on the GPU in step 5. Cost uses
[Google's launch price](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-6-flash-3-5-flash-lite-3-5-flash-cyber/)
of $0.30 and $2.50 per million input and output tokens, without the search. The runs themselves were free.

| Difference in questions handled correctly | Points | 95% interval |
|---|---|---|
| Kept setup against fixed | +12.5 | 5.8 to 20.8 |
| Kept setup against splitting only | +8.3 | 3.3 to 14.2 |
| Kept setup against one retry without splitting | +4.2 | 0 to 10.0 |
| Splitting only against fixed | +4.2 | −0.8 to 10.0 |
| 14 passages against fixed | −2.5 | −9.2 to 4.2 |

The intervals resample questions, with both runs of a question kept together.

## Which question types gain

Successes over both runs, so out of twice the number of questions:

| Type | Fixed | Kept setup | Gain |
|---|---|---|---|
| Several documents | 8 of 20 | 15 of 20 | **+7** |
| Revisions | 12 of 16 | 16 of 16 | **+4** |
| Everyday wording | 12 of 20 | 15 of 20 | **+3** |
| Lookup | 30 of 32 | 31 of 32 | +1 |
| Compliance | 15 of 16 | 15 of 16 | 0 |
| No answer in the corpus | 16 of 16 | 16 of 16 | 0 |

The type of a real question is not known in advance, so the agent is not switched on by type. Two
signals route it instead, and they largely pick the types that gain:

- The planner split 14 of 60 questions: 9 of 10 about several documents, 3 of 8 about revisions and
  2 others. For the rest, the plan costs about 170 tokens and 0.6 s.
- A failed check led to a retry on 16 of 60. Half of these are the questions without an answer. That
  retry gains nothing and nearly triples their input tokens. The risk was that trying again would
  produce an invented answer. That did not happen in any setup or run.

## Where the gain comes from

The kept setup handled 15 more answers correctly than fixed search over the two runs:

- **6 from splitting.** The power dissipation of three detectors is in three separate reports, and
  one query found only some of them. More passages from the same query did not help.
- **4 from a new search** that found what the first one had missed.
- **5 from a second look.** The first answer was already right but a false alarm of the review
  had stopped it. This repairs step 6 more than it improves search, and a second look can also let
  a wrong answer through.

## What it does not do

- Wrong answers that pass the checks are never retried. 7 of 82 shown answers are wrong with fixed
  search and 8 of 98 with the agent, so the share stays at about 8%.
- Splitting can push out a good passage. On "Did the RH1021 and the HSYE-117RH both stay within
  specification?" the split lost the RH1021 test. In run 1 the rules still counted that half answer
  as right. In the other direction, they reject a complete answer about test margins, because it
  says "3 decibels (dB)" or copies "10 P°C" from the PDF.
- "Which standard governs this system, and what is its current revision?" failed in every setup. The
  first part was found, but nothing tells the model which revision is current. That belongs to step 8.

## Limits

- 60 questions, written by Claude and not yet reviewed. 10 of them need several documents. Real use
  may have fewer of those, and then the gain is smaller.
- One writer model. A smaller local model may plan worse, so the agent is off by default.
- Dropping the second retry was decided on these same questions, and it rests on one of them.
- The number check misread "K^-1" and LaTeX powers. That was fixed after a trial on 9 of these questions,
  and changes none of the 338 saved answers of earlier steps. The prompts were not changed after the trial.

## Reproduce

Every reply and search is stored, so this repeats both runs without a call to Gemini or a GPU:

```bash
GEMINI_API_KEY=unused uv run rag-agent --model gemini:gemini-3.5-flash-lite --vectors none \
  --ranking eval/results/step-5/ranking-bge.json --out eval/results/step-7 --run 1   # and --run 2
```

The API uses the agent by default since 28 December 2026. Set `RAG_VECTORS` to get the search it was
measured with. `RAG_AGENT=0` turns it off.
