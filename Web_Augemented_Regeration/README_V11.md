# V11 — Temporal intelligence and source provenance

Apply after V10 (and V7.1/V8/V9). Copy the eight production Python files, `test_v11.py`, and this README into your existing project directory, backing up local changes. No new third-party dependencies. The patch was built from the previously delivered V9/V10 and V7.1 source files; it is not a fresh checkout of your local worktree.

- `freshness.py`: conservative ISO dates from explicit article meta tags, single Article JSON-LD object, and recognized crawler metadata. Preserve provenance and flag conflict/future/order errors. Never use retrieval time as publication time. Dates are publisher assertions, not independently validated. Does not automatically extract event/effective dates: the generator and verifier distinguish these using the actual evidence text.
- `source_quality.py`: weak government/academic hostname hints and soft host diversity for comparable ranked candidates (within five score points). Preserve slots reserved for query coverage. Different hosts do not prove independence, and identical hosts may have independent authors.
- `search.py`: one supplemental filtered search per research round for recognized temporal requests. Retain unrestricted search and interleave the two lists before RRF to avoid duplicate contributions for the same query. A filtered search returning nothing leaves unrestricted results intact. Filters are broad discovery hints; not exact calendar windows. Explicit retrospective questions retain archive coverage. DDGS backend support varies.
- `ranking.py`: contextual primary-source and independence instructions; domain hints are weak signals.
- `crawl.py`: retain broad Markdown, extract metadata and final URL; bypass Crawl4AI cache for recognized temporal queries (per installed library support). Retrieval timestamp records when the result was received.
- `llm.py`: include provenance/date metadata for every selected source.
- `verification.py`: distinguish publication, event and effective dates; check applicability; flag uncertainty rather than assume freshness. Still uses the same model, so not independent factual validation.
- `agent.py`: apply supplemental time filtering and coverage-preserving host diversity, expose filter in result.

## Run

```
python -m unittest -v test_v11.py test_v10.py test_v9.py test_evaluation.py test_accuracy.py test_v7.py
python main.py
```

Try `/web What is the latest stable Python version?`, `/web What was the Python version in 2020?`, `/web What is the difference between publication and effective dates for a law?` and `/web Compare current official API pricing for OpenAI and Anthropic`.

Run the V8 evaluation framework with the same environment, modes and review criteria as V10:

```
python evaluation.py run --version v11 --rounds 2 --limit 3 --timeout 300 --output benchmarks/v11_smoke.jsonl
python evaluation.py report --run benchmarks/v11_smoke.jsonl
```

Then run the full dataset using a new output file and removing `--limit 3`. Review time-sensitive answers against authoritative references as of the run date. Use the same captured source results where possible for controlled comparisons. Compare freshness accuracy, answer correctness, citation support, coverage and latency. Do not infer accuracy improvements from test counts.

## Limits

Temporal detection is heuristic and mostly English; can miss or over-trigger searches. Broad DDGS filters may be ignored by particular backends. Each temporal round adds up to one logical search (and retries); crawling remains capped at five selected URLs per round. Exact publication/event/effective dates can be missing, wrong or disputed. No full public-suffix/publisher-ownership resolution, hard credibility guarantee, or independent model verifier. No new security boundary. Live Groq, DDGS, Crawl4AI and BGE tests were not run here. 69 offline tests passed on a fixture composed of previous upgrade files and a reproduction of the previously inspected citation module.

## Commit locally after review

```
git add freshness.py source_quality.py search.py ranking.py crawl.py llm.py verification.py agent.py test_v11.py README_V11.md
git diff --cached
git commit -m "Add temporal search and source provenance"
git push origin main
```
