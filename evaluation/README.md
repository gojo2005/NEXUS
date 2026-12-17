# NEXUS evaluation

Run these modules in order from the project root in a fresh Python process per command.

```powershell
Set-Location D:\NEXUS
.\venv\python.exe -B -m evaluation.benchmark_retrieval
.\venv\python.exe -B -m evaluation.answer_evaluation
.\venv\python.exe -B -m evaluation.benchmarks
.\venv\python.exe -B -m pytest tests/test_evaluation.py -q
```

The first and third scripts set Hugging Face offline mode before importing the models. They require cached BGE weights, use four Torch CPU threads and temporary SQLite, checkpoint, vector and document paths. Keep other CPU workloads idle. The JSON artifacts in [results](results/) are replaced on rerun. [RESULTS.md](RESULTS.md) records the measured run.

## Dataset and metrics

[golden_dataset.json](golden_dataset.json) contains authored scenarios. Passage IDs concatenate a document key and its one-based passage number. Two adjacent passages form a parent. Keep IDs, binary judgments and control cases aligned when editing. Qdrant IDs are fixed inside the benchmark for stable ordering.

Precision divides unique relevant hits by K, including empty slots. Recall divides by all labeled passages. Reciprocal rank uses the first hit within K or zero. Binary nDCG discounts each hit by 1/log2(rank + 1) and divides by the ideal score. Results are unweighted query means. Parent results retain their first matched child ID. Context recall independently checks for each full labeled passage in the returned text.

## Answer evaluation

Pass one atomic claim per list entry, an evidence map keyed by S1, S2 and so on, and reference passage texts to `evaluate`. The offline controls pair six deliberately varied answers with the saved reranked top three for each question. Validity counts resolved [S#] occurrences, coverage counts claims with at least one resolved marker. No markers yields null validity and citation support. Extractive proxies check reference coverage, full claim matches anywhere in evidence and matches to the particular cited passage. Unmatched claims need review. Paraphrases can fail these checks.

Semantic scoring requires an explicit `--live-judge` flag on the answer module. It sends the selected questions, claims and evidence to the configured Groq model. The optional `--budget` accepts 1 through 5 requests, default 2. Retries are disabled and failures count. Output goes to `answers_live.json`. Each dimension scores 0 for none, 1 for partial and 2 for complete relevance, faithfulness or citation correctness. Unsupported claims are identified by one-based index. Treat judge outputs as estimates.

## Timing

The timer uses wall-clock milliseconds. Warm p95 is the nearest-rank percentile. The first observation of each path is kept separately. Shared imports and database setup precede the timer. Individual first calls can share already initialized components. The benchmark runs inside Python and excludes network transit, browser rendering and server startup.
