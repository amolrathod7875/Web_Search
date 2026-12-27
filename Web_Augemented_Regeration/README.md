# AI Web Search Engine

Live web-first research using DDGS, Crawl4AI, BM25, optional BGE and Groq. Run from this directory:

```bash
conda activate web-env
python -u main.py
```

`main.py` is the stable entry point; `main_v16.py` is a compatibility alias. Ordinary questions and `/web QUESTION` use live web evidence; `/chat QUESTION` is the only direct-chat mode. `/auto` (default) selects a research budget and permits one bounded local repair even when the planner selects Quick. Explicit `/quick` uses one web round and no repair; `/smart` and `/deep` allow up to two/three web rounds and one local repair. `/clear`, `/help`, `exit` work as usual.

Keep your existing `.env` and credentials private. For broader evidence coverage, set `WEB_V16_EVIDENCE_TOKENS=2000` (with `WEB_EVIDENCE_TOKEN_BUDGET=2200`, `WEB_REQUEST_TOKEN_BUDGET=7000`). Existing `WEB_V16_RERANK=adaptive` keeps BM25 for ordinary questions. A successful first pass uses three logical LLM calls; local repair can add two. Token quotas and latency vary. Exact evidence-span, numerical and source-reference checks remain mandatory; incomplete verified answers are labelled partial. The review is a model judgment, not proof of truth.

Run `python -m unittest -v test_v16.py` for offline regression tests. Live DDGS/Groq quality and performance must be measured independently. Legacy modules are retained. Benchmark runners support `--engine adaptive` to evaluate the current web-first engine (fixed Quick/Smart/Deep from `--rounds`), or `--engine legacy` for historical comparison. Do not commit `.env` or private content.

## Evidence completeness and recovery

- Evidence windows are contiguous original page text, prefer sentence and paragraph boundaries, and retain nearby headings/lead-ins when possible. Target 60 words, hard cap 90, overlapping windows; this cannot preserve arbitrarily long sections in a single passage.
- Selection stays within the existing 2,000-token evidence budget, with a facet term-coverage weighting and at most 12 passages. Prior accepted references can be pinned within 55% of the budget during repair, leaving capacity for new facts.
- Recovery carries earlier units only when their cited passage text and IDs are unchanged and present; the next audit reviews the combined draft. The audit can explicitly repair a wrong reference using selected exact spans from another passage already supplied. Numeric checks, exact evidence checks, source checks and the no-web-no-answer policy remain active.
- The latest completed review governs the answer. Older partial results are not reused after a completed rejection or new crawled pages that have not been reviewed. A recovery exception is logged separately from the returned answer's matching issues. Each audit reports accepted/draft unit counts. These are model-assisted judgments, not measured factual accuracy.
- First-pass target remains three logical LLM calls; one local repair adds two. A single optional truncated-audit retry adds one more call. More web rounds can use more calls. Groq minute and daily quotas are unchanged, so retry delays may persist. No new search provider or dependencies.

## Accuracy gate before frontend development

First test `/web Explain me RAG`, `/web Why choose DBMS over a traditional file system?`, and a current-information query with an explicit date/entity. Inspect the actual cited passages, not just the links or model verdict. Test one case with unavailable evidence and confirm the engine refuses to invent an answer.

The existing independent-review benchmark can now run the adaptive engine:

```bash
python benchmark_v14.py run --engine adaptive --version accuracy-smoke --rounds 2 --limit 5 --pause 60 --output benchmarks/accuracy_smoke.jsonl
python benchmark_v14.py review --run benchmarks/accuracy_smoke.jsonl --output benchmarks/accuracy_smoke_review.csv
```

Fill the review CSV against the saved evidence and independent reference sources. Score intent, correctness, completeness and applicable freshness 0–2; count supported/factual claims and correct citation instances. Review failures as well. Report with:

```bash
python evaluation.py report --run benchmarks/accuracy_smoke.jsonl --review benchmarks/accuracy_smoke_review.csv
```

After smoke tests, run the entire held-out dataset (30 cases; omit `--limit` and choose a new output filename). The benchmark uses explicit Smart mode here, not auto, and records engine choice, code/config fingerprint, latency and logical calls. An initial proposed release gate is at least 90% independently reviewed correctness and completeness, at least 95% supported claims and correct citations, no fabricated sources, and sensible clarification/refusal on unsupported or ambiguous requests. Check ordinary-query median latency with and without rate-limit delays; target <=15 s when no provider throttling, but measure rather than promise it. High-stakes or legal use needs stricter separate validation, current law sources and careful scope controls. These targets have not yet been achieved or measured. Do not infer accuracy from unit tests or model PASS alone.

## Compact numbered-evidence verification

The verifier now receives the same selected passages as generation, divided into numbered contiguous sentence or line spans. Its compact JSON response identifies passage IDs and one-based span numbers rather than reproducing lengthy quotes. Python resolves the selected spans from the original evidence snapshot, checks exact membership and source references, and retains the existing numeric-literal guard. An explicit alternative passage ID can correct an inaccurate draft citation. Unknown, duplicate or out-of-range span IDs and contradictory support mappings are rejected. The legacy literal-quote format remains supported for compatibility. The semantic entailment and coverage judgments are still made by the model; valid span references do not prove factual correctness.

Drafts are prompted to express one main factual point per unit (preferably 15–35 words) and audits use concise rejection reasons. Ordinary audits retain the 1,300–1,500 completion-token cap. On `Incomplete LLM response: length`, one retry per question is permitted with a requested cap of 2,200, subject to the existing shared request budget. Explicit Quick mode never adds this retry. Set `WEB_AUDIT_LENGTH_RETRY=0` to disable the optional retry. Truncated JSON is never accepted. The extra retry may cause additional provider throttling. The normal successful path remains three logical LLM requests; a repaired path may take five, or six with a truncation retry.

No provider, dependency or entry-point changes. Retain your existing `.env`. Run `python -u main.py`. Before another architecture update, measure several actual queries and independently inspect their claims and citations; offline tests do not establish live accuracy or latency. DDGS can still have intermittent upstream failures, and the Groq account's TPM/RPD limits are unchanged.

## Multi-provider planning gateway

Use one authorized Cohere API key for this standalone project. The gateway uses Cohere's V2 Chat API through Python's standard library; no new SDK is needed. Keep `GROQ_API_KEY` and `GROQ_MODEL` unchanged. Add the following to your private local `.env`:

```dotenv
COHERE_API_KEY=your_authorized_key
COHERE_MODEL=command-r7b-12-2024
WEB_PLANNER_PROVIDER=cohere
WEB_GENERATOR_PROVIDER=groq
WEB_VERIFIER_PROVIDER=groq
WEB_LLM_FALLBACK=1
WEB_PROVIDER_DEBUG=1
```

By default (if task provider settings are absent), all tasks stay on Groq. With the above settings, Cohere performs the single consolidated planning call and Groq generates and verifies the answer. A transient Cohere failure or invalid structured planning envelope can trigger one Groq fallback; there is no same-provider retry or key rotation. Configuration/authentication errors are surfaced, not hidden by fallback. Set `WEB_LLM_FALLBACK=0` to disable cross-provider fallback. Use only keys and quotas authorized for this project. Never commit `.env`. The explicit `/chat` command and legacy agent continue to use Groq.

Provider routing and input/output token usage (when reported by the provider) are printed per completed call; `logical_llm_calls` counts engine-level requests, not physical provider fallback attempts. Set `WEB_PROVIDER_DEBUG=0` to hide token usage lines. Provider rate limits and token accounting differ; these logs do not predict quota resets. The gateway has not been tested against live Cohere or Groq APIs in this environment.

Experimental: `WEB_GENERATOR_PROVIDER=cohere` routes draft generation to Cohere for all modes; do not enable for production or legal research before independent evaluation. Verification must remain on Groq for this release. `WEB_PLANNER_PROVIDER=groq` restores the previous planner.

Audit structure/JSON failures now receive one bounded retry in recovery-enabled modes, sharing the existing truncation retry budget (`WEB_AUDIT_LENGTH_RETRY=1`); explicit `/quick` remains capped at three logical calls. The retry reports only safe local schema diagnostics and the required unit IDs. Evidence and numeric validation are unchanged. Unverified claims are not published if the retry fails.

Run `python -u main.py` and try `/web Explain me RAG`. Expect `LLM route: planning -> Cohere`, followed by Groq generation and verification. Run `python -m unittest -v test_v16.py` for offline gateway and verification tests. No changes to DDGS, Crawl4AI, BM25, BGE or the permanent entry point are needed.

## Stabilization: broad explanations and planner recovery

The terminal entry point remains `python -u main.py`. Replace only the files in this update; keep the local `.env` and existing DDGS configuration.

- A clarification must be an actual question, not a status message such as `No clarification needed.` or an instruction to the answer writer.
- A conservative local educational plan is available for standalone `explain me TOPIC`/overview requests if the model's plan fails. No history is copied into that local plan. The fallback is for planning only: all factual answers still require crawled evidence and review.
- Broad educational requests in auto mode use at least Smart research. A broad explanation needs at least three independently supported units (four in Deep) before it can receive PASS. This is a depth heuristic, not proof of semantic completeness. Explicit brevity and narrow questions are not subject to that floor. Unsupported statements are never added to satisfy the floor.
- Cohere planning timeouts use a 10-second socket timeout; clear educational requests can recover locally without an additional Groq planning request. This is not a hard end-to-end wall-clock deadline.
- Cohere V2 usage reporting now checks `usage.tokens` before the legacy `meta.tokens` field.

Recommended settings (retain your existing authorized keys):

```dotenv
WEB_PLANNER_PROVIDER=cohere
WEB_GENERATOR_PROVIDER=groq
WEB_VERIFIER_PROVIDER=groq
WEB_LLM_FALLBACK=1
WEB_PROVIDER_DEBUG=1
```

For a separate controlled comparison only, `WEB_GENERATOR_PROVIDER=cohere` sends drafting to Cohere and retains Groq verification. Use one authorized key per provider in this application. No account rotation or quota pooling is implemented. Review provider limits and usage. The verifier still depends on Groq availability.

Offline test: `python -m unittest -v test_v16`. Live tests: start a clean session with `/auto`, then ask `/web explain me AI` and `/web explain me RAG`; use `/quick` for a narrow factual question. Save logs, inspect the sources and independently judge answer quality. A PASS label is not independent accuracy evidence. Frontend work is deferred pending live evaluation.

## Depth, intent and CPU latency update

- For `explain ...` requests, the generator targets 4/6/7 supported units in Quick/Smart/Deep respectively, with minimum floors of 3/4/5. These are coverage heuristics, not proof of correctness; unsupported content is still rejected. Smart/Deep have a modestly larger generation allowance. Narrow requests are not subject to these broad-explanation floors.
- Keep the original user request separate from the resolved topic. Explicit `Radis Cache` is normalized to `Redis Cache`; a cited, immediately preceding matching explanation can disambiguate `Radis` follow-ups. A standalone RADIS query is not globally rewritten. The model can propose close spelling corrections, so intent quality still needs live testing. The audit is instructed to reject unrelated entities even if their facts are individually true.
- `WEB_V16_RERANK=adaptive` defaults to BM25 on CPU, including Deep. On CUDA, Deep may use BGE. `WEB_V16_RERANK=always` explicitly enables BGE (subject to `WEB_RERANKER`); `off` disables it. Reuse exact pair scores during a single research request. Stop further research when a later round yields no new usable pages.
- `/deep QUESTION`, `/smart QUESTION`, `/quick QUESTION`, and `/auto QUESTION` are now valid one-query mode overrides; the standalone commands still set the session mode.
- Existing Groq/Cohere routing is unchanged. Separate keys in the same Groq organization do not increase the organization quota. Do not rotate keys to circumvent limits. Check the official provider limits page for your authorized quota.

Test: `python -m unittest -v test_v16.py`. Mocked regression tests are not a live accuracy or latency benchmark. No new dependency or frontend change.

## Research termination and quota efficiency

The reviewer can explicitly reject a repeated claim with `redundant with unit N`. Python discards that claim only if N is a distinct, accepted unit with valid evidence. A PASS still requires the reviewer's completeness decision, no essential gaps, and the existing minimum-depth check. If redundancy is the only rejection and the depth floor is met, an incomplete review can stop with PARTIAL rather than spend more requests on duplicate information. Unsupported claims, invalid references and genuine missing information remain subject to the existing checks.

For a deliberately narrow allowlist of standalone, stable computing explanations (for example Bloom filter, DBMS, Redis cache, RAG), if a later research round finds new pages but the subsequent provider call fails, return the last completed partial review with its original evidence and an explicit warning that the new pages were not audited and may change the answer. Other questions keep the stricter previous behavior. A completed later audit always supersedes earlier approvals; this is not an assertion that new evidence cannot contradict an older answer. The fallback does not apply to current events, legal, medical, financial, personal or other unrecognized questions. The review verdict remains PARTIAL, never PASS.

For controlled quota-efficiency testing, keep `WEB_PLANNER_PROVIDER=cohere` and `WEB_VERIFIER_PROVIDER=groq`. Compare `WEB_GENERATOR_PROVIDER=groq` against `WEB_GENERATOR_PROVIDER=cohere` in separate runs. One authorized key per provider; no rotation, no new dependencies. Cohere generation is experimental and not independently validated. A successful first pass uses three logical model requests; with Cohere generation, only one of those requests goes to Groq, excluding fallback/retries. Fewer duplicate-driven requests should reduce quota pressure, but provider throttling and incomplete answers can still occur.

Run `python -m unittest -v test_v16` for offline tests and `python -u main.py` for live testing. Compare `/smart Explain me Bloom Filter` and `/deep Explain me Bloom Filter` with the same configuration, then repeat on the alternate generator. Check false positives, absence of false negatives in a standard correctly implemented insertion-only Bloom filter, insertion/lookup, tradeoffs and limitations against sources. The internal PASS is not an independent factual score. Preserve the logs and use the benchmark runner before frontend development.


## Dedicated Groq generation and verification credentials

For the active adaptive engine (`main.py`, also used by the adaptive benchmark), configure two distinct, authorized Groq credentials in the local `.env`:

```dotenv
GROQ_API_KEY=your_generation_key
GROQ_API_KEY_01=your_verification_key
GROQ_MODEL=openai/gpt-oss-120b
COHERE_API_KEY=your_existing_cohere_key
COHERE_MODEL=command-r7b-12-2024
WEB_PLANNER_PROVIDER=cohere
WEB_GENERATOR_PROVIDER=groq
WEB_VERIFIER_PROVIDER=groq
WEB_LLM_FALLBACK=1
WEB_PROVIDER_DEBUG=1
```

Keep your existing search, ranking and budget settings. Generation uses `GROQ_API_KEY`; factual review and all its repair attempts use `GROQ_API_KEY_01`. Groq planning fallback and legacy chat use the primary key. The older legacy agent is unchanged. A missing or identical verifier credential causes a clear error; there is no key failover or rotation. Both clients retain the original budget guard, provider-directed retry rules and conservative model-wide daily cooldown. Keys in the same organization share its quota: task separation does not increase that quota. Use only authorized keys and permitted workload allocations. Logs display variable names, never key values. Restart the process after editing `.env`. Do not commit secrets.

Run `python -m unittest -v test_v16 test_v152` for offline regression tests and `python -u main.py` for a live test. Expect `Groq credential slot: generation -> GROQ_API_KEY` and `Groq credential slot: verification -> GROQ_API_KEY_01` with provider diagnostics enabled. Live provider connectivity, factual quality and latency are not validated by the tests.

## Bounded search and incomplete-audit recovery

This update responds to the ingestion/embeddings test report. Keep the existing
Cohere planner, dual fixed Groq credentials, Bing/Google allowlist, URL validation,
RRF, and evidence ranking configuration. No additional dependencies.

Optional `.env` settings (defaults shown):

```dotenv
DDGS_TIMEOUT=5
DDGS_STAGE_TIMEOUT=15
DDGS_TOTAL_SEARCH_TIMEOUT=25
WEB_GROQ_TIMEOUT=15
```

The search scheduler runs logical queries concurrently with at most three blocking
DDGS workers in the process. Bing/Google remain the only explicitly requested
backends, with fallback on insufficient results. A per-attempt await deadline is
DDGS_TIMEOUT + 1 seconds, bounded by the shared stage deadline. Completed results
are retained even if another query or fallback times out. Freshness-filtered and
unfiltered results are merged before RRF. The adaptive engine also limits cumulative
search-stage waiting across rounds. These budgets bound async waiting, not total
answer time: crawling, model calls, ranking and provider retry delays are separate.
A blocking DDGS worker cannot be forcibly interrupted; late results are ignored,
worker count is bounded, and process exit can still wait for outstanding workers.
Smaller time budgets can reduce evidence coverage; do not compensate by inventing
claims or bypassing verification. Increase the configured budgets only if needed.

The verifier key is checked locally after planning and before internet research.
The Groq clients both use an explicit SDK timeout; there is no automatic credential
rotation or extra timeout retry. Existing organization-level cooldown and retry
handling is unchanged. `WEB_RATE_LIMIT_RETRIES=1` is an optional latency-oriented
setting; it can reduce successful recovery from a transient 429.

For otherwise structurally valid audits that omit some expected IDs, existing
citation/number/quote checks still apply to each returned row. Omitted IDs are
marked unverified. If any rows pass, return only those rows as PARTIAL, without
regenerating the whole answer for that omission. An empty or entirely invalid
audit remains a failure and follows the existing bounded retry policy (explicit
Quick has no repair). Unknown/duplicate IDs still fail closed. A partial result
is not proof of full accuracy or completeness. Explicit rejections are not
ignored and earlier claims are not automatically reinstated.

Offline checks:

```bash
python -m unittest -v test_v16.py test_v161.py
```

Live regression: compare `/quick Explain me working of Ingestion and Embeddings`,
`/smart Explain me working of Ingestion and Embeddings`, and `/deep Explain me
working of Ingestion and Embeddings`. Measure independently judged accuracy,
coverage, elapsed time and provider calls. Also test `/smart Explain me RRF in
information retrieval` (the acronym is ambiguous outside this context). No live
provider performance or accuracy has been established by these offline tests.
