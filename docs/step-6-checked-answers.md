# Step 6: checking answers against their sources

> Scores on this page are from before the [review of the reference answers](reference-review.md), which corrected several and changed no decision.

**Result, by our automatic rules:** a second reading by Gemini 3.5 Flash-Lite, which also sees the question, cuts wrong
answers among those shown from 25.6% to 12.7%. It withholds 24% of answers. Two published
fact-checking models hardly help here, because our wrong answers are mostly *in the source*. They
answer a different question from the one that was asked.

| Check | Decision | Why |
|---|---|---|
| Review by an LLM that sees the question | **Keep** | Flags 38 of 61 wrong answers and 19 of 177 right ones |
| Named items (`H4RG-22555`, "Revision D") | **Keep** | Flags 5 of 61 wrong and 1 right, costs nothing, says what is missing |
| Numbers and units, by rule | **Keep as a guard** | Catches 104 of 113 planted wrong digits, but no real error in these runs |
| MiniCheck (DeBERTa-v3-large) | **Drop** | Little better than chance on real answers (AUROC 0.59) |
| LettuceDetect (ModernBERT-large) | **Drop** | Chance on real answers |
| Reranker score as a threshold | **Drop** | Better than the two models, worse than the review at the same share shown |

## What was tested

The checks ran over 238 saved answers from five runs: Qwen3 4B and Gemini Flash-Lite, with keyword
search (step 4) and with the chosen search (step 5). By the rules of step 4, 61 of them are wrong.
Nothing was generated again, so all checks judge the same answers.

A check only helps if it *separates* right from wrong. AUROC is the chance that a right answer
scores above a wrong one: 0.5 is a coin toss. Answers to the same question are not independent, so
the intervals resample whole questions.

| Score | AUROC | 95% interval |
|---|---|---|
| Gemini review, flag | **0.76** | 0.67 to 0.84 |
| Gemini review, stated confidence | 0.71 | 0.63 to 0.80 |
| Reranker score of the best passage | 0.66 | 0.52 to 0.79 |
| MiniCheck, weakest sentence | 0.59 | 0.50 to 0.68 |
| Named items | 0.54 | 0.50 to 0.59 |
| Numbers by rule | 0.50 | 0.49 to 0.53 |
| LettuceDetect, weakest word | 0.50 | 0.39 to 0.61 |

## Error against share shown

![Wrong answers among those shown, against the share of answers shown](step-6-coverage.svg)

A system can always look safer by refusing more. So checks are compared at the same share of answers
shown. With 76% shown, 12.7% are wrong after the review and 21.0% after a reranker threshold. The
difference is 8 points (95% interval 3 to 15).

The rule is simple: an answer with any problem is returned with `supported: false` and the reason.
No threshold is fitted, so there is none to overfit. If the reviewer cannot be reached, the
answer also counts as not supported.

| Answers | Wrong before | Wrong after | Right answers lost |
|---|---|---|---|
| Chosen search, Gemini writes (93) | 10.8% | 7.0% | 3 of 83 |
| Chosen search, Qwen3 4B writes (56) | 30.4% | 12.1% | 10 of 39 |
| Answers to unanswerable questions (8) | 8 wrong | all 8 withheld | none |

The review costs about 2,660 input tokens and 0.7 s per answer. For the setup with Gemini
as writer the evidence is thin: 4 of 10 wrong answers were caught.

## Why the fact-checking models fail here

They ask whether a sentence is supported by a text. Typical wrong answers of ours are:

- the noise of detector H4RG-21225 when the question names H4RG-22555, which is not in the corpus;
- a power output from a design study when the question asks what was measured in orbit;
- an older revision's water limit when the question asks for the current one.

Each sentence is supported. LettuceDetect gives the study's reactor time of 17 to 19 days a support
of 0.98, and it is still not the 15 to 18 days that the report recommends.

They do work for what they were built for. With one digit changed in 26 right answers, AUROC is 0.76
for MiniCheck and 0.81 for LettuceDetect. But at the usual cut-off of 0.5, MiniCheck also rejects
54% of the unchanged right answers, probably because tables and headings are unlike its training text.
When the number is swapped for another one *from the same passage*, both drop to 0.58 and
0.66 (11 answers), and the rule check catches none by design.

## What reading showed

I read all 19 right-by-rule answers that the review flagged. Six are in fact wrong or contradict
themselves, for example "Yes, NASA-STD-5001A is the current standard [...] The latest revision,
Revision B with Change 3". Our rules look for the key facts and miss a wrong statement beside them.

- The review is therefore somewhat better than the table says.
- Four of the six are from Qwen3 4B with the new search. Its 75% in step 5 is an upper bound, and
  67% is closer. Both Gemini scores are unaffected by this reading.

## Agreement with a person

Pallav labelled 50 answers without seeing the scores: 25 that the rules call wrong and 25 they call
right. "Right" here means that the answer fully answers the question.

| Judge | Agrees with the labels | Kappa | 95% interval |
|---|---|---|---|
| Rules | 27 of 50 | 0.08 | -0.17 to 0.33 |
| Gemini review | 30 of 50 | 0.08 | -0.19 to 0.37 |

**This is close to chance, so the automatic scores are not confirmed.** Measured with these labels,
the review hardly helps: 16 of the 50 answers are wrong before it (32%) and 10 of the 34 it lets through
(29%). The figures at the top of this page hold only if the rules are right.

I read all 23 disagreements between the rules and the labels. The labels do not show that the rules are
wrong either, for three reasons:

- **The page left out the reference answer.** An answer that quotes an older revision, or 17 to
  19 days where the report recommends 15 to 18, looks right from its own passages. That was a mistake in
  how I set the labelling up.
- **Some labels go against the page's own criteria.** For example, an answer about another detector and an
  answer that says "we cannot determine" are marked as answering the question. Some complete
  answers are marked "Partly".
- **Some rules are too strict.** "There is no requirement for CDS noise" is right, but fails because
  the model did not also set its verdict to "insufficient".

The labels do support one finding: 21 of the 25 answers that the rules call wrong are marked as fully
supported by their passages. Our errors are mostly not invented facts.

Three answers were discussed with Claude before they were labelled. Without them the kappas are 0.04
and 0.01.

### Second round, marked by Claude

A second page showed the reference answer beside the 23 disputed answers and 7 undisputed ones. Pallav
asked Claude to mark them, and Claude did, by reading each answer against its passages, the source
report and the reference. **This is not independent validation.** Claude also wrote the questions, the
references and the rules, and had seen some of these scores before.

| Compared with Claude's marks on the 30 answers | Agrees | Kappa | 95% interval |
|---|---|---|---|
| Rules | 26 of 30 | 0.71 | 0.43 to 0.93 |
| Gemini review | 19 of 30 | 0.33 | 0.07 to 0.59 |
| Pallav's first round, without the reference | 11 of 30 | -0.12 | -0.40 to 0.16 |

The 30 answers were chosen because most were disputed, so these shares do not hold for all answers.

- **The rules held in 19 of the 23 disputes** and in all 7 undisputed cases. A typical dispute is an answer that
  gives one of two values, or the value of a superseded revision. It looks right until the
  reference is beside it.
- **The rules were wrong four times.** Once they were too strict, on the CDS noise requirement. Three
  times they were too kind: they accepted "water ice has been identified" where the report calls it a
  possibility, a plan described as a fact, and a comparison without the factor for metal. So the
  scores in these reports are more likely slightly too high than too low.
- **Two references are not the only right answer.** The Pu-238 report gives 15 to 18 days in its
  summary and 17 to 19 days in its body. "How long can a piece stay up there?" can mean the limit or
  the real time. Both have since been reworded.
- **The review misses more than it seemed.** By these marks it let 10 of the 20 wrong answers
  through. Most were incomplete or outdated, not contradicted by their passages.

Every mark, with its reason, is in `eval/labels/round-2/labels.jsonl`. A person who did not build
the system still has to repeat this before the scores count as confirmed.

## Multi-document summaries

Six topics, up to 6 documents and 18 passages each, written by Gemini Flash-Lite in two ways:

| Way | Points | Documents cited | Points that join documents | Calls | Model time |
|---|---|---|---|---|---|
| Notes per document, then join | 32 | 21 of 36 | 2 | 42 | 34 s |
| One prompt with all passages | 24 | 18 of 36 | 3 | 6 | 8 s |

**One prompt is the default.** Notes per document cover slightly more documents for seven times the
calls, and do not join them better. They stay in the code for topics whose passages do not fit in
one prompt.

The number check dropped no point. I read 20 random points against their sources. 19 are supported,
and one turns a conditional risk ("if new information reveals ...") into a plain statement.

The summaries are accurate but weak: they mostly list single facts, and only 5 of 56 points
join documents. For two topics only 2 of the 6 documents are cited. Six topics with one run each are
a trial, not a measurement.

## Limits

- The rules label right and wrong, and a first round of hand labels does not confirm them. A second round by Claude does, but Claude built the rules (see above).
- Flash-Lite reviews its own answers in three of five runs. It flagged 9 of 21 wrong answers there and
  29 of 40 of Qwen's. Its own mistakes may also just be harder to see. A different reviewer was not
  tested.
- Only eight of the answers tested respond to unanswerable questions.
- A flagged answer is only withheld. Searching again instead is step 7.

## Repeat it

```bash
uv run rag-checks <run.jsonl> ... --with code          # also minicheck, lettucedetect, provider:model
uv run rag-coverage <run.jsonl> ... --checks data/runs/checks
RAG_REVIEWER=gemini:gemini-3.5-flash-lite uv run uvicorn agentic_rag.api:app
```
