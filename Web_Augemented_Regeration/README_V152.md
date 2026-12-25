# V15.2 — Groq quota compatibility

Based on the V15.1 local hotfix. Replace these modules in Web_Augemented_Regeration after reviewing local edits. No remote commits. The guard targets the reported GPT-OSS 120B 8,000 TPM quota, not its model context window.

Install: `python -m pip install tiktoken` (the counter uses o200k_base, with chat overhead allowance; first tokenizer use may download encoding data). If unavailable it falls back to a conservative UTF-8 byte count, which may select fewer passages. No real tokenization or live API inference was executed in the offline fixture.

Settings in `.env` or shell:

```
WEB_REQUEST_TOKEN_BUDGET=7000
WEB_EVIDENCE_TOKEN_BUDGET=2200
WEB_MAX_COMPLETION_TOKENS=2400
WEB_GENERATION_TOKENS=1400
WEB_RATE_LIMIT_RETRIES=2
WEB_TOKEN_DEBUG=1
```

These are heuristic local budgets, not guarantees of Groq accounting. The same compacted, complete passages and IDs go to generation, factual and coverage verification. Pinned contradictory evidence is mandatory; if it cannot fit, fail explicitly rather than discard it. Other passages may be excluded, reducing evidence coverage. All three verification gates remain active. Claim batches now contain two units, so there can be more calls than before. Each request is guarded, including planning and ranking; oversized requests fail locally, rather than silently dropping prompt text. The wrapper retries 429 only with a valid Retry-After interval of at most 60 seconds (up to twice); 413 is surfaced, not retried unchanged. SDK automatic retries are disabled to avoid multiplying retries. A request-size cap cannot enforce the account-wide rolling TPM quota. Additional provider quota or pacing may still be needed. Shorter completion budgets can result in length errors on difficult questions. For more headroom, lower WEB_EVIDENCE_TOKEN_BUDGET or use a higher quota; do not raise WEB_REQUEST_TOKEN_BUDGET beyond the account limit without accounting for overhead. The proxy is designed for the project's chat completions usage, not a full SDK wrapper.

Test locally: `python -m unittest discover -v`. Start with `WEB_RERANKER=off python -u main.py`, then enter `/clear`, `/deep`, `/web Explain me why RAG reduces hallucination` separately. Repeat with BGE enabled after the request succeeds. The patch does not change routing or lower BGE candidate workload automatically. If still failing, share sanitized stage output and HTTP status, not raw provider bodies or keys. Keep `.env` untracked.

Offline fixture: 147 tests passed (including 10 new budget tests and an updated batching expectation). Mocked requests and byte-count fallback only; actual Groq/tokenizer/BGE integration is unverified.
