# Step 8: document revisions and compliance checks

**Result, by our automatic rules.** The search now looks only in the edition of a standard that the
question means. Answers that cite a wrong edition fell from 15 to 0, on both question sets. The
number of right answers did not change measurably. The compliance check compares one reported result
with one requirement. With real search it gave a verdict on 153 of 168 cases, 150 of them right, and
sent 15 to a person. It passed none of the 65 failures.

| Part | Decision | Why |
|---|---|---|
| Search only the edition the question means | **Keep, on by default** | Wrong editions cited: 15 to 0. No overall harm on the original 60 questions |
| Only label old editions as superseded | **Drop** | 13 answers still cite a wrong edition |
| Let code compare the extracted values, alone | **Drop** | Right in 155 of 168, against 160 for the model judging alone |
| Give a verdict only where both ways agree | **Keep** (`POST /check`) | 3 wrong verdicts instead of 8, for 15 cases sent to a person and twice the tokens |

## Revisions

The metadata tells which documents are editions of the same standard. A question that names no edition
gets the current one, a question that names one gets that one, and a comparison of two gets one
search for each. If the question asks which edition is current, the revision history is added.
Code: `src/agentic_rag/rag/revisions.py`.

**30 new questions** cover ten requirements whose value changed between editions. Each is asked
without naming the standard, naming the standard, and naming an older edition. One run with Gemini 3.5
Flash-Lite, hybrid search and the reranker:

| Setup | Handled correctly, of 30 | Wrong answers shown | Shown answers citing a wrong edition |
|---|---|---|---|
| One search, all editions | 26 | 2 | 14 of 28 |
| One search, meant edition only | 27 | 1 | **0** |
| Agent of step 7, all editions | 27 | 2 | 15 of 29 |
| Agent, old editions labelled | 25 | 4 | 13 |
| **Agent, meant edition only (kept)** | 27 | 1 | **0** |

On the **original 60 questions**, one run, the agent went from 55 to 56 handled correctly and from 15 to
0 answers citing a wrong edition. Three questions got better and two worse, so the +1 is not a gain.

- "Citing a wrong edition" is strict. Many of those answers list the value of every edition, correctly
  labelled. Only two of the 15 gave an outdated value as the answer. That is why the number of right
  answers hardly moves.
- One of them is the drinking water question: 2.0 kg from an old edition, where the current one asks
  for 2.5 L. The new search corrects it, in both question sets.
- One question still fails. The current spacesuit requirement gives no fixed pressure, but its
  explanation mentions 40 kPa, and the answer presents that as the requirement.
- The question on the current edition of NASA-STD-5019 now gets the right answer, but the second
  reading rejects it, so it still counts as a failure.
- The agent adds nothing over one search on these 30 questions, which each ask for one thing.

## Compliance checks

Two ways to decide, on the same passages:

- **Comparing:** the model extracts the limit and the result with quotes. Code checks the quotes,
  converts the units and compares. If a report states only a conclusion, that conclusion is used.
- **Judging:** the model reads the passages and gives the verdict.

The answer can be pass, fail or insufficient evidence. The sets are scored apart, because they show
different things. "Real" means passages from real NASA reports.

**With real search** (8 passages, 168 cases, one run):

| Set | Comparing | Judging | Both agree | Right where they agree |
|---|---|---|---|---|
| Synthetic reports, 100 | 95 | 96 | 93 | 92 |
| Revision checks, 20 | 16 | 18 | 16 | 15 |
| Real reports, first set, 24 | 23 | 23 | 24 | 23 |
| Real reports, second set, 24 | 21 | 23 | 20 | 20 |
| All, 168 | 155 | 160 | 153 | 150 |

**With the right passages handed over:**

| Set | Comparing, first version | Comparing, changed | Judging | Both agree | Right where they agree |
|---|---|---|---|---|---|
| Synthetic reports, 100 | 98 | 96 | 95 | 93 | 92 |
| Revision checks, 20 | 19 | 20 | 18 | 18 | 18 |
| Real reports, first set, 24 | **15** | 22 | 24 | 22 | 22 |
| Real reports, second set, 24 | not run | **17** | 23 | 16 | 16 |

### What this shows

- **Synthetic reports were misleading.** They always state a number, so the first version looked nearly
  perfect. Real reports often say only that a part "stayed within specification", and it failed on 9 of 24.
- **The fix looked better than it was.** It raised the first real set from 15 to 22, but that set had led
  to the fix. On 24 cases written afterwards, before any run, it got 17.
- **The plan expected code to beat the model at comparing. It did not.** The model alone got every unit
  conversion and every near-limit case right. Code loses cases when the extraction goes wrong.
- **They fail differently.** The model alone tends to use a number that is about something else, such as
  the CO2 in the test chamber instead of in the suit. Comparing tends to say "insufficient".
  It also passed failures: 2 of 65 with the right passages, 1 of 65 with search. The model alone passed
  none, and the two never agreed on passing a failure.

### The three wrong verdicts on which both agree, with search

- A reverberation time measured in the test hall was judged as if it were the cabin's.
- A motor result was compared with another requirement of the same standard, 80% instead of 20%.
- A report saying that no parameter went out of specification was not accepted for line regulation.

## Limits

- One run per setup. No setup was repeated, so differences of a few cases can be chance.
- Claude wrote the questions, the cases, the labels and the rules. Nobody else has checked them.
- Two labels are arguable: whether "should" makes a requirement, and the 40 kPa explanation above.
- The agreement rule was chosen after seeing the results with the right passages. The run with search came
  later and has new passages and replies, but the same cases.
- Neither real set is unseen any more. A further change needs new cases.
- No failure passed in 65 cases still allows a true rate of up to about 5%, and 41 of the 65 are synthetic.
- The wrong-edition search was measured on standards with clean metadata. It relies on that metadata.
- Reporting conflicts between documents, which the plan listed, is only partly done. A check warns when a
  report's numbers and its own conclusion disagree. Nothing looks for documents that contradict each
  other, and the question about the contradiction inside NASA-STD-7002 (18 °F or 50 °F) was answered
  wrongly in the last run.
- A failed check is a finding for an engineer. NASA standards allow approved exceptions.

A check with both ways uses about 6,700 input tokens with search, about $2.70 per 1,000 checks at the price
used in step 7. The runs were free.

## Repeat it

The replies and searches are stored in `eval/results/step-8/` and `eval/results/step-7/`, so the scores
can be recomputed without a model:

```
python -m agentic_rag.evaluation.compliance --model gemini:gemini-3.5-flash-lite \
  --passages search --ways code direct both --out eval/results/step-8/compliance
```
