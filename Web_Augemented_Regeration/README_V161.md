# V16.1 — Search retrieval diagnostic hotfix

Applies to the V15.3 search modules used by V16. Replace only `search.py` and `web_urls.py`. Add `probe_search.py` and `test_v161.py`. No new dependencies. Keep `main_v16.py` and the adaptive modules unchanged. Back up any local edits before replacing files.

Changes: recognize explicit DuckDuckGo and Google destination parameters and the common Bing a1 base64 destination format; accept alternate explicit URL fields; reject opaque redirects instead of guessing; report per-reason counts; fetch up to 10 raw results for the ordinary five-result budget; support up to six configured backend attempts. Explicit nonpublic hosts/IPs are rejected, but this is not comprehensive SSRF protection (DNS/redirect validation would require additional controls).

Test search independently without Groq:

```sh
python probe_search.py 'advantages of DBMS over file system' --backends auto,mojeek,yahoo,google,bing
```

For a clean search-only test, run:

```sh
DDGS_BACKEND=auto DDGS_FALLBACK_BACKENDS=mojeek,yahoo,brave,bing,duckduckgo python -c "import asyncio; from search import search_web; print(asyncio.run(search_web('advantages of DBMS over file system',5)))"
```

Set DDGS_BACKEND and DDGS_FALLBACK_BACKENDS to working backends from your probe in `.env` (the exact set depends on installed DDGS). Start with an engine that returns direct URLs. Environment variables exported in your shell can override `.env` values. Only after search succeeds, run `python -u main_v16.py` and `/web why DBMS over file system`. Avoid additional LLM calls while search is failing.

Regression: `python -m unittest -v test_v161.py test_v153.py test_v16.py` (35 offline tests passed; DDGS/Groq calls and model inference mocked). Live backend behavior not tested here. A working backend is not guaranteed. If all backends reject or fail, share the probe output, and consider a supported search API for production reliability instead of loosening factual safeguards.
