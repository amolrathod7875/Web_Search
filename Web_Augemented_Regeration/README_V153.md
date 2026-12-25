# V15.3 — Daily quota and redirect recovery

Apply after V15.2. Back up/review locally modified files before replacement. No new dependencies. No GitHub mutations were performed.

The provider reported 100/100 daily requests consumed; the prior 8,000 TPM fix is unrelated to this daily limit. The shared client detects a daily request/token quota HTTP 429, derives a cooldown from Retry-After or the reported duration (60-second probe fallback if unknown), and prevents additional network calls for that model in the same process until the cooldown expires. Restarting the process does not restore server quota. Ordinary short HTTP 429 retries retain the V15.2 behaviour. The agent stops at planning/ranking checkpoints instead of crawling after a known daily quota failure; no verification gates are removed. The router exposes the quota message when it fails. No automatic model or key substitution. Different-model quota is handled by the same client guard, but the agent's early-stop checkpoints track its primary model. This is not a proactive daily quota counter or distributed rate limiter.

Search rejects opaque DuckDuckGo `/go/`, `/l/` and `/redirect` wrappers if no explicit valid `uddg` target is available. It tries bounded alternate DDGS backends when a search yields no usable URLs, or when invalid URLs reduce the requested result count. Explicit encoded destinations are still supported. The crawler also rejects unresolved final wrappers and very short/obvious challenge content. This is a quality heuristic, not a full anti-bot detector; some legitimate short pages may be excluded. Other providers may also fail, and no snippets are promoted to verified evidence. Backend selection is configurable:

```bash
export DDGS_BACKEND=google
export DDGS_FALLBACK_BACKENDS=bing,brave,duckduckgo
```

Search-only smoke test, without Groq:

```bash
python -c "import asyncio; from search import search_web; print(asyncio.run(search_web('retrieval augmented generation reduces hallucinations', 5)))"
```

Check that URLs point to real articles. When the provider dashboard confirms quota is available, test with BM25 first:

```bash
WEB_RERANKER=off python -u main.py
```

Enter `/quick`, then `/web Explain me why RAG reduces hallucination`. If this succeeds, test BGE and deep mode separately. The patch does not reduce normal LLM call counts; further call consolidation and measured accuracy/cost comparisons are recommended. No live API, DDGS or BGE execution was done in this environment.

Regression: `python -m unittest discover -v`. 156 offline tests passed against the previous V15.2 fixture, including nine new tests. Syntax checks passed for patch modules.
