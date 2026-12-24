# V9 — Query decomposition and reciprocal rank fusion

Local upgrade for the V7.1 + V8 project. No remote writes, no new dependencies, no UI changes. Install V7.1 first (especially its `verify_partial` function). Back up local changes, then copy `agent.py`, `search.py`, and `ranking.py` over the existing modules, and add `planner.py`, `fusion.py`, `test_v9.py` and this README. Keep `query.py`, `crawl.py`, `evidence.py`, `llm.py`, `verification.py`, `citations.py`, V7 interface files and V8 benchmark files unchanged.

## What changed

- Original question and existing validated rewrite remain separate searches. Smart/deep mode can add distinct subtopic queries, generated and checked in two structured LLM calls (one call if no subtopics are proposed). Invalid output falls back to the original search plan. Quick mode has no extra decomposition calls.
- Search results preserve their originating query and rank; RRF merges duplicate URLs with `k=60`. URL identity normalizes hostname case, default ports, fragments and common tracking fields while retaining meaningful query parameters. It is not a complete canonical URL system or an SSRF defense. URLs and snippets remain untrusted.
- The pre-crawl ranker sees query ranks and RRF scores, prioritizes relevance to any requested subtopic, and accepts only valid candidate IDs. The coverage selector keeps the best-ranked result and allocates remaining slots to uncovered focused queries when eligible candidates exist. Query membership is only an estimate of coverage, not proof of content relevance. If the ranking API fails, unverified RRF order is used for candidate selection, and downstream verification remains required.
- Previously attempted normalized URLs are skipped across rounds. Evidence selection considers all searched queries, including earlier-round ones. Final answer and verification still use the original question.
- DDGS remains sequential to avoid adding provider concurrency. Default backend remains `auto`; if DuckDuckGo works better locally, use `export DDGS_BACKEND=duckduckgo`. Three attempts with 20-second DDGS timeout configuration replace five attempts with 30 seconds. This is not a hard deadline; DDGS and thread shutdown can exceed that configuration.

## Budgets

| Mode | Initial queries (max) | Total logical queries (max) | Candidate results before deduplication (max) | Crawl slots (max) |
|---|---:|---:|---:|---:|
| Quick | 2 | 2 | 10 | 5 |
| Smart | 4 | 6 | 30 | 10 |
| Deep | 5 | 9 | 45 | 15 |

Follow-up rounds retain the V7.1 limit of two new queries. Search retries may add provider requests. More query calls may increase latency and quota use. The planner/validator and ranker remain model-based, and RRF does not establish source credibility or factual truth. Coverage is a pre-crawl heuristic; passage-level coverage, dates and claim mapping will be addressed in later versions.

## Test

```bash
python -m unittest -v test_v9.py test_accuracy.py test_v7.py test_evaluation.py
python main.py
```

Try `/deep` then `/web Compare Python and Java for AI libraries, runtime performance and deployment`; also try `/web expalin me Agetic AI` to inspect intent preservation. Check the printed research objectives and whether sources actually cover the requested requirements. The new offline tests pass along with the previous suites in a local harness with mocked external services and a reproduced citation module. Live DDGS/Groq/Crawl4AI have not been tested.

## Evaluate fairly against V7.1

Keep the V7.1 baseline logs. Use the identical dataset, rounds, timeout, selected IDs and review rubric. For a three-case smoke comparison (if you ran the corresponding V7.1 smoke):

```bash
python evaluation.py run --version v9 --rounds 2 --limit 3 --output benchmarks/v9_smoke.jsonl
python evaluation.py report --run benchmarks/v9_smoke.jsonl
```

For the full benchmark:

```bash
python evaluation.py run --version v9 --rounds 2 --output benchmarks/v9.jsonl
python evaluation.py review --run benchmarks/v9.jsonl --output benchmarks/v9_review.csv
python evaluation.py report --run benchmarks/v9.jsonl --review benchmarks/v9_review.csv --output benchmarks/v9_summary.json
```

Fill in the independent review CSV before reporting reviewed accuracy. Time-sensitive answers need contemporary references. Compare correctness, completeness, citation support, failure rate and latency; a change in live results between runs is a confounder. No accuracy gain is claimed before independent evaluation. Keep raw benchmark data and secrets out of public Git history.

## Commit locally

```bash
git add agent.py search.py ranking.py planner.py fusion.py test_v9.py README_V9.md
git diff --cached
git commit -m "Add query decomposition and reciprocal rank fusion"
git push origin main
```

References: DDGS project documentation https://github.com/deedy5/ddgs ; Cormack, Clarke, Buettcher, SIGIR 2009, https://research.google/pubs/reciprocal-rank-fusion-outperforms-condorcet-and-individual-rank-learning-methods/ .
