# V14 — Paired accuracy benchmarking

Add `benchmark_v14.py`, `benchmark_holdout.json` and `test_v14.py` to your V13 project. No production modules are replaced and no new dependencies are required. The V8/V13 `evaluation.py` and original `benchmark_questions.json` remain necessary. `test_log.txt` contains offline regression results; it is not a live benchmark.

## 1. Smoke test, then freeze a baseline

```bash
conda activate web-env
python -m unittest -v test_v14 test_v13 test_v12 test_v11 test_v10 test_v9 test_evaluation test_accuracy test_v7
python benchmark_v14.py run --version v13-smoke --rounds 2 --limit 3 --output benchmarks/v13_smoke_v14.jsonl
```

The V14 runner defaults to the new 30-question holdout. For development smoke tests or parameter tuning, explicitly use `--dataset benchmark_questions.json`. Use fresh file names for different experiments. The runner saves each question, records a source-file fingerprint, allowlisted environment settings, Python/dependency versions, research budget, and dataset hash. It resumes only when the configuration and code match. It never deliberately records API keys or the entire environment, but answers, queries, issues and evidence may contain sensitive material; keep JSONL/CSV reports private. Source hashes describe local files, not proof of deployed versions or upstream model revisions. The existing evaluation deadline is best-effort; underlying blocking library work may outlive a cancelled task.

## 2. Compare BM25-only vs BGE on the development dataset

```bash
WEB_RERANKER=off python benchmark_v14.py run --dataset benchmark_questions.json --version v13-bm25 --experiment reranking --rounds 2 --output benchmarks/bm25.jsonl
WEB_RERANKER=bge python benchmark_v14.py run --dataset benchmark_questions.json --version v13-bge --experiment reranking --rounds 2 --output benchmarks/bge.jsonl
python benchmark_v14.py review --run benchmarks/bm25.jsonl --output benchmarks/bm25_review.csv
python benchmark_v14.py review --run benchmarks/bge.jsonl --output benchmarks/bge_review.csv
```

These are live A/B comparisons, not strict fixed-evidence ablations. Inspect recorded passage metadata and logs for actual BGE use, as the engine may fall back to BM25. Configuration records do not prove that inference succeeded. For a controlled reranking experiment, capture the same raw crawl outputs and run the two rankers on those identical passages; this package does not implement replay of raw pages. For claim/coverage comparisons use actual saved V11/V12/V13 code snapshots, not bypass flags. Copy the V14 runner and dataset into each snapshot alongside its existing evaluation module. V7.1 must also have the V8 evaluation module. Use the same dataset, budgets and comparable models/settings. Existing V8 logs can be compared if matching, but may lack fingerprints. Do not overwrite code versions or invent baseline results.

## 3. Review independently

Use the existing CSV template, and inspect the original JSONL source passages and original authoritative sources. Reference hints are starting points, not a verified gold-answer collection. For current facts check sources as of each response timestamp, record exact URLs, quotations and dates in `notes`. The suggested reviewer is a human or a qualified independent review process; do not have the same generator simply score itself. Where possible blind the reviewer to system labels and randomize presentation using a separate review workflow; the supplied CSV is not automatically blinded.

Score intent, correctness, completeness and freshness (only when marked applicable) 0/1/2: 0 incorrect/missing, 1 partially correct, 2 fully correct for the rubric. Give failed/empty answers zero for correctness and completeness; do not drop them. An appropriate clarification can score 2 when clarification is expected. Fill factual-claim and citation-instance counts, including unsupported claims and omitted citations. A no-answer may have zero factual claims; its correctness/completeness still must be scored. A blank is unreviewed, not zero. Review all cases in both runs. Only paired reviewed rows count in each comparison metric; denominators are shown. Counts are micro-averaged across the matched questions. The report computes wins/ties/losses and a descriptive paired bootstrap interval (for >=10 scored pairs) for 0/1/2 scores. This interval cannot establish generalization beyond the selected questions or account for upstream time variation, review bias, or correlated cases.

```bash
python benchmark_v14.py compare --a benchmarks/bm25.jsonl --b benchmarks/bge.jsonl --review-a benchmarks/bm25_review.csv --review-b benchmarks/bge_review.csv --output benchmarks/reranking_comparison.json
```

With no review files, factual scores remain null. The compare command rejects different dataset hashes/selected IDs, incomplete runs and altered question/answer/source/date/criteria fields in review sheets. It reports B minus A in percentage points, paired coverage, per-category scores, operational diagnostics and individual failure cases. The old V8 `evaluation.py report` still works for internal runs.

## 4. Final holdout and external comparison

Only after tuning on the development set, run the full new holdout once for each frozen version. Avoid repeatedly tuning on it. It is new relative to the 100 development questions, not a secret benchmark or a guarantee of model-training independence. Use the same question subset in each run and comparable as-of dates.

```bash
python benchmark_v14.py run --version v13-final --rounds 2 --output benchmarks/v13_holdout.jsonl
python benchmark_v14.py external-template --system 'ChatGPT Search (record actual mode)' --output benchmarks/chatgpt_capture.json
```

Manually ask the same questions, in fresh chats with the given history for follow-up cases. Match the intended task and enable web search where appropriate; for ambiguity cases accept clarification rather than forcing an answer. Copy the complete actual answer, source URLs and ISO capture timestamp with timezone into each record. Preserve citation locations in the answer when copying; URLs alone do not establish citation support. Use the actual model/mode as `system`. Do not copy reference criteria into prompts or manufacture missing results. Capture both systems close in time. External import does not query ChatGPT and does not assign internal verification, latency, or routing metrics. It records only what you provide.

```bash
python benchmark_v14.py import-external --input benchmarks/chatgpt_capture.json --output benchmarks/chatgpt_holdout.jsonl
python benchmark_v14.py review --run benchmarks/v13_holdout.jsonl --output benchmarks/v13_holdout_review.csv
python benchmark_v14.py review --run benchmarks/chatgpt_holdout.jsonl --output benchmarks/chatgpt_holdout_review.csv
# Complete both reviews before comparison.
python benchmark_v14.py compare --a benchmarks/v13_holdout.jsonl --b benchmarks/chatgpt_holdout.jsonl --review-a benchmarks/v13_holdout_review.csv --review-b benchmarks/chatgpt_holdout_review.csv --output benchmarks/final_comparison.json
```

Use `--rounds 1`, `2`, `3` in separate runs to compare research budgets. The benchmark forces web research for most cases; it is not a representative measure of overall chat-router accuracy. Router accuracy is evaluated only on explicit router cases. Model PASS and structural citation validity are diagnostics, never independent truth scores. No live calls or independently graded answers were produced while creating this package.

## Local commit

```bash
git add benchmark_v14.py benchmark_holdout.json test_v14.py README_V14.md
git diff --cached
git commit -m "Add paired accuracy benchmarking and held-out evaluation"
git push origin main
```

Keep `benchmarks/` outside version control (add to `.gitignore` locally). No GitHub edits were made by the assistant.
