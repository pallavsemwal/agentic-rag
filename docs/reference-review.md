# Review of the reference answers

On 2026-12-27 Pallav reviewed the second round of answer marks and named four references worth checking.
All four were real problems. Claude then checked the references of all 60 questions against the source
documents, not only against the passages that a page had shown.

**This is still not independent validation.** Claude wrote the questions and checked them. The labels stay
provisional, as Pallav recommended, until a person who did not build the system repeats the check.

## The four points

| Question | What the source says | Change |
|---|---|---|
| Q6, power of three detectors | The report on H4RG-21225 states a total of 3.49 mW twice (pages 5 and 6). Its own Table 3 gives 3.330 V × 0.997 mA + 3.355 V × 0.679 mA, about 5.6 mW. It is lowest either way (6.1 and 6.35 mW for the others) | The reference says so, and both totals count as right |
| Q8, how long debris may stay up | Could mean NASA's limit or the real lifetime | Reworded to ask for the longest time NASA allows |
| Q21, 10 °C in Fahrenheit | NASA-STD-7002B with Change 1 says 50 °F on page 20 and 18 °F on page 31. As a difference, 18 °F is right | Kept, because this contradiction is what the question tests |
| Q29, days in the reactor | The report gives 12–15, 15–18, 17–19 and 18 days in different places | Replaced by a question on the decay time, 12 days everywhere in the report |

## The other 56

Every quote is on its page. No reference had a wrong value, but some were incomplete, and some rules were
too kind or too strict:

- **Too kind (4).** Water ice stated as found where the report calls it one explanation. A goal described as
  something done today. A comparison of two parts that says one part is missing. A comparison of glass
  with metal without the value for metal.
- **Too strict (3).** "Almost its entire workforce" instead of 80%. "3 decibels" instead of "3 dB". "There is no
  requirement" without the matching verdict field.
- **Reference text or quote (3).** The end-of-life factor for glass, the first appearance of FIPS Level 1, and a
  quote on joint separation that came from the sentence on yield.

The old questions are kept in `eval/questions-60-v1.jsonl`. Notes in `eval/questions-60.jsonl` say what to know
about a question.

## What it does to the scores

Saved answers were scored again. For step 7, Gemini also answered the two reworded questions, so all 60 count.
For steps 4 to 6 the old answers to those two no longer fit, so "after" covers the other 58 questions (50
with an answer in the corpus).

| Score | Before | After |
|---|---|---|
| Gemini, right with keyword search (step 4) | 56% | 58% |
| Gemini, right with the chosen search (step 5, two runs) | 81% and 83% | 76% and 80% |
| Gemini, gain from the chosen search | 26 points (13 to 39) | 20 points (8 to 32) |
| Qwen3 4B, right with keyword search, then the chosen search | 52%, 75% | 52%, 78% |
| Wrong among shown, before and after the review (step 6) | 25.6%, 12.7% | 25.9%, 13.3% |
| Handled correctly, fixed search (step 7, two runs) | 45 and 48 of 60 | 45 and 48 of 60 |
| Handled correctly, the kept agent (step 7, two runs) | 55 and 53 of 60 | 55 and 54 of 60 |
| Gain from the agent | 12.5 points (5.8 to 20.8) | 13.3 points (5.8 to 21.7) |
| Wrong among shown, the kept agent | 8 of 98 | 6 of 97 |

**No decision changes.** Gemini's gain from the new search is smaller than reported. The rules were changed after
seeing the marks, so comparing the new rules with those same marks would prove nothing. The agreement
figures in step 6 therefore stay those of the old rules.

The reports of steps 4 to 7 keep the figures of their time. The files in `eval/results/step-4`, `step-5` and
`step-6/coverage.json` and `step-7` hold the new scores.

One thing stood out for step 8: the kept agent shows about 49 answers per run, and 15 of them cite a superseded or
draft revision that the question did not ask for.
