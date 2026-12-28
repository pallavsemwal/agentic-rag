# Step 9: size and cost of 10,000 documents

28 December 2026. Scaled from the 1,000 documents we have: the 174 standards and 19 chosen reports stay,
and 9,807 random reports take the place of 807. Ranges are 95% bootstrap intervals over those 807.

| | Estimate | Range |
|---|---|---|
| PDFs | 26 GB | 21 to 31 GB |
| Pages | 231,000 | 204,000 to 261,000 |
| Chunks | 524,000 | 471,000 to 583,000 |
| Vectors (half precision) | 1.1 GB | 1.0 to 1.2 GB |

## Time

| Job | Where | Time | Based on |
|---|---|---|---|
| Download 9,000 new reports | cloud | about 5 hours | 830 reports took 25 minutes |
| Extract text and cut chunks | cloud | about 10 minutes | 378 pages a second on the sample |
| Embed 452,000 new chunks | **your PC** | about 1 hour | 71,786 chunks took 9.4 minutes on the RTX 4070 |

The PC needs only the chunk text, not the PDFs. That is about 100 MB to download and about 0.9 GB of
new vectors to upload.

## Memory and search speed, measured with 524,000 chunks

The sample's chunks were repeated to reach that number, on the 4-core cloud machine.

| | 71,786 chunks | 524,000 chunks |
|---|---|---|
| Keyword search, P95 | 1 ms | 11 ms |
| Exact vector search, P95 | 7 ms | 55 ms |
| Building the keyword index at start | 9 s | 61 s |
| Memory while running | 0.6 GB | about 3.5 GB (2.9 measured, plus about 0.6 for texts that repeating did not copy) |

- Exact vector search stays under the plan's limit of 100 ms, so an approximate index is not needed yet.
- Reranking reads 50 passages whatever the size, so its time does not grow.
- 3.5 GB is a problem on the PC, which often has less than 2 GB free. Searching there would need
  other programs closed, or vectors read from disk. The tests can run in the cloud instead.

## Money

| | Cost |
|---|---|
| Download, text extraction, embedding | $0 |
| Gemini for testing (about 120 questions, 400 calls) | $0 on the free tier, about $0.30 if paid |
| Gemini in use | about $2.50 per 1,000 questions if paid |
| Google Cloud, GPU running only when used | about **$1.05 an hour** |
| Google Cloud, GPU always on | about **$765 a month** |

- Gemini uses the launch price noted in step 7, and 6,500 input and 226 output tokens per question.
- Google Cloud means one Cloud Run instance with an L4 GPU, 4 CPUs and 16 GB, the smallest that GPU allows:
  $0.0001867, 4 × $0.000018 and 16 × $0.000002 a second
  ([prices](https://cloud.google.com/run/pricing), [minimum size](https://docs.cloud.google.com/run/docs/configuring/services/gpu)).
  The price page I could read was a copy from October. Storage and traffic are extra and small.
- An instance that starts from nothing first loads its index and models, which takes over a minute.
- Always on would use up the $100 budget in four days. On demand, it pays for about 95 hours.

## Not included

Docling, descriptions of figures by a vision model, and a paid vector database.
Nothing has been downloaded yet.
