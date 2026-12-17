# Phase 11 results

**Dense retrieval led the passage ranking on this corpus.** Parent expansion exposed more of the labeled text at the cost of longer contexts. These measurements support keeping retrieval choices configurable.

## Retrieval

Six synthetic documents, 48 passages, 24 questions and 45 positive judgments. Each configuration used the same inputs. The benchmark timed the installed stages in sequence, sharing their outputs. Hybrid times sum the measured stages through the named step. Dense and BM25 each requested 20 candidates, RRF used 60, and the cross-encoder scored a mean of 25.54 candidates per question.

Warm results cover one pass over 24 questions. All ranking metrics use K = 3. Times are milliseconds.

| Method | P@3 | R@3 | MRR@3 | nDCG@3 | Context recall | Mean | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | .528 | .854 | .917 | .820 | .854 | 53.40 | 31.74 | 227.69 |
| BM25 | .319 | .542 | .604 | .504 | .542 | 3.36 | 2.74 | 7.69 |
| Hybrid RRF | .431 | .708 | .813 | .692 | .708 | 56.85 | 34.10 | 234.34 |
| RRF + reranking | .486 | .792 | .806 | .742 | .792 | 1697.21 | 1490.66 | 3568.05 |
| Reranking + parents | .319 | .542 | .806 | .559 | .938 | 1697.23 | 1490.67 | 3568.14 |

Parent merging keeps a single representative child per context. The lower ID-based recall omits relevant siblings present in the text. Context recall rose from 79.2% to 93.8% while mean returned characters rose from 224 to 351. The paired parent layout favors expansion. Reranking improved RRF recall by 8.3 percentage points but slightly reduced reciprocal rank.

The cold 48-passage index took 1320.08 ms including embedding initialization. First-query dense, BM25 and RRF took 39.06, 3.18 and 42.31 ms after indexing. First reranking alone took 13533.56 ms including model loading. Warm reranking alone averaged 1640.36 ms, median 1459.93 ms and p95 3422.06 ms. It dominated hybrid CPU time. Investigate candidate-count tradeoffs on a larger held-out corpus before changing defaults.

## Answer checks

Six synthetic control answers contained ten claims and nine markers. Eight markers resolved, eight claims had a valid marker and five markers pointed to exact support. Nine claims matched some retrieved evidence. The injected unsupported duration was flagged. Mean reference-text coverage was 75%. Swapping two valid identifiers passed identifier validation and failed both support checks. A correctly cited unrelated claim received zero reference coverage.

These controls exercise the evaluator. They cannot establish generated answer quality. Groq judging was disabled.

## Performance

Windows, Python 3.11, Torch 2.15.0, Sentence Transformers 6.3.0, four CPU threads. Cached BAAI/bge-small-en-v1.5 and BAAI/bge-reranker-base. Each path has one first observation and ten subsequent samples. Times in ms. With ten samples p95 is the observed maximum.

| Operation | First | Warm median | Warm p95 |
|---|---:|---:|---:|
| PDF ingestion, six native-text pages, 48 chunks | 3384.01 | 1528.50 | 1756.99 |
| Sequential agent graph | 85.86 | 86.39 | 87.09 |
| Parallel agent graph | 63.31 | 46.05 | 47.01 |
| Standard research, cache miss | 123.43 | 111.66 | 174.44 |
| Standard research, cache hit | 28.34 | 28.24 | 34.95 |
| First SSE answer chunk, miss | 96.26 | 91.25 | 100.32 |
| SSE through terminal event, miss | 122.22 | 119.06 | 126.58 |
| Structured report | 3.86 | 3.37 | 4.32 |
| Markdown export | 2.41 | 2.44 | 3.13 |
| PDF export | 570.86 | 20.04 | 24.15 |

PDF ingestion used real local parsing, embedding and Qdrant with OCR and vision off. Graph timings alternate concurrency 1 and 2 on identical web and academic tasks. Mock tools slept 20 + 20 ms for web and 40 ms for academic. Planning and synthesis used instant fixtures. Research timings include the route handler, SQLite history and checkpoint workflow where applicable. SSE timing starts before handler entry. Reports include the database read and use a short synthetic answer. The first-call column excludes process startup and shared setup.

## Gemini and limitations

The configured gemini-3.5-flash-lite client initialized with a 30 s timeout, zero retries and default sampling. A simulated timeout retained native text and images, emitted a warning, stopped further vision attempts for that document and allowed partial ingestion. Mixed response blocks now preserve plain text and ignore null entries. Live provider availability, OCR accuracy and vision quality remain unverified. The synthetic workload and small sample sizes limit generalization.

## Candidate résumé statements

- Built a reproducible five-configuration retrieval benchmark over 24 labeled questions and 48 passages, measuring 85.4% dense Recall@3.
- Measured 46.7% lower median graph latency with parallel workers and 74.7% lower median research latency on SQLite cache hits in a controlled mocked-provider benchmark.

Both reductions use 100 × (1 − variant median / baseline median). They compare execution modes in the same build.

## Reproduce

Verification passed all six targeted tests and all 104 tests in the single full regression run (42.96 s, zero skips or warnings).

From D:\NEXUS run the following in PowerShell. See [methodology](README.md), [retrieval samples](results/retrieval.json), [answer controls](results/answers.json) and [timing samples](results/performance.json).

```powershell
.\venv\python.exe -B -m evaluation.benchmark_retrieval
.\venv\python.exe -B -m evaluation.answer_evaluation
.\venv\python.exe -B -m evaluation.benchmarks
```
