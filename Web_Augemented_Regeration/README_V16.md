> Current installation and entry point: see [README.md](README.md). The instructions below are the historical experimental release notes; `main.py` now launches the adaptive engine.

# V16 — Adaptive, quota-aware live web search (experimental)

## Install and test

This is an additive experimental runner for the **V15.3** project. Extract the Python files into `Web_Augemented_Regeration`, next to the existing `main.py`, `llm.py`, `evidence.py`, `claims.py`, `token_budget.py`, `search.py`, `crawl.py` and other modules. Do not replace or remove the existing application. No new dependencies: keep the previous environment, including tiktoken. The optional BGE dependency is only needed when semantic ranking is enabled.

```bash
conda activate web-env
cd ~/Desktop/Web_Search/Web_Augemented_Regeration
python -m unittest -v test_v16.py
python -u main_v16.py
```

No API credentials are included. Keep existing `.env` private. Suggested additions to `.env`:

```dotenv
WEB_V16_RERANK=adaptive
WEB_V16_EVIDENCE_TOKENS=1400
```

Retain the existing V15.3 limits (`WEB_REQUEST_TOKEN_BUDGET=7000`, `WEB_MAX_COMPLETION_TOKENS=2400`, `WEB_EVIDENCE_TOKEN_BUDGET=2200`, etc.). V16 uses its own smaller completion caps. This does not change the provider's TPM or RPD quota. `WEB_RATE_LIMIT_RETRIES=1` is an optional lower retry setting for interactive testing; using fewer retries may produce more quota errors. The existing SDK guard handles HTTP 413/429 and the process-local daily-quota cooldown.

## Commands

- Ordinary text and `/web QUESTION`: live search, never silently answer from LLM knowledge.
- `/auto`: planner chooses budget; `/quick`, `/smart`, `/deep`: select one, two or three web research rounds, respectively.
- `/chat QUESTION`: explicit direct conversation without internet.
- `/clear`: clear session history. `exit`: quit.

## What changed

- Single structured planning call combines query rewriting, complexity, objectives and distinct search terms. Punctuation-normalized and near-identical search queries are deduplicated. RRF replaces LLM website ranking in the V16 path; source selection prefers hostname diversity. Search and crawl implementations are reused.
- Compact 80-word passages (12-word overlap) are scored by BM25 for broad question and objectives. The final evidence budget is part of the selection process, with diversity and redundancy penalties rather than selecting 15 large chunks and blindly discarding most. Metadata is retained in the compact view; publisher dates are still unverified. Objective selection is a heuristic, not a guarantee of coverage.
- `WEB_V16_RERANK=adaptive`: BM25 in Quick/Smart, BGE in Deep, at most 12 pairs per evidence-selection attempt, one broad query. `always` permits BGE for every mode, `off` disables it; `WEB_RERANKER=off` also disables it. This is mode-adaptive, not a learned reranker decision. BGE can still be slow on CPU. BGE failures fall back to BM25. The reranker has not been exercised on real model weights in this environment.
- Generation emits factual units with passage IDs rather than model-formatted citation strings. A single consolidated audit assesses entailment, completeness, contradictions and scope; Python checks the exact quotations, referenced IDs and numeric literals, then renders `[n]` citations. A model's support verdict is not independent factual truth. This is less granular than V15.3's three separate checks; measure accuracy before adopting it as the default. The numerical literal guard is intentionally conservative and can reject valid conversions or paraphrases. No uncited draft is shown as verified.
- Smart/Deep can attempt one local evidence-reselection recovery across all research rounds before a new search. New search queries come from the original approved search anchors and planned objectives, not raw web text or untrusted model gap text. Search quality/intent validation relies on the planner and deduplication, and there is no formal privacy or security guarantee; do not submit confidential material. A previously verified partial snapshot survives a later error, but is not combined with separately audited later drafts. `PASS` requires a complete current audit. `PARTIAL` is explicitly labelled.

## Measure rather than assume

For the first smoke test, make sure the provider quota has reset. In V16 select `/smart` and enter:

```
/web explain me the advantage of DBMS over traditional file system
```

Then run `python -u main.py` (legacy V15.3) with the same question and mode and comparable available quota. Compare terminal timings, logical requests (V16 reports these, not HTTP retry counts), supported content, sources and failures. Use a fresh conversation for each run and record whether BGE is enabled. Live results can change. Independently check that security, integrity, transactions, concurrency and redundancy advantages are cited accurately. Try RAG hallucination and a dated cricket question after that. Avoid tuning on the held-out questions.

Ordinary first-pass success targets three logical model calls (planning, draft, review). Recovery can cost more calls. Smaller per-request prompts do not guarantee the sum of successive calls stays within 8,000 TPM; actual token consumption and provider limits govern latency. This is not a paid quota workaround. Do not rotate fake accounts to evade limits. Legitimate approved provider capacity is the appropriate route if more quota is required.

The V14/V15 benchmark scripts still import the legacy agent; they do not automatically benchmark V16. For now use the terminal comparisons above; integration with the common evaluation harness is a separate step. All new tests run with mock provider/crawler/search responses; tokenizer fallback is used in the offline container. There is no live Groq, DDGS, Crawl4AI or BGE validation or measured speedup yet.

## Commit after review

```bash
git add adaptive.py adaptive_evidence.py main_v16.py test_v16.py README_V16.md
git diff --cached
git commit -m "Add adaptive web-first research runner"
git push origin main
```

No changes were pushed by the assistant. Do not commit `.env`, keys or private benchmark evidence.
