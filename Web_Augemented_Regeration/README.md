# AI Web Search Engine

Live web-first research using DDGS, Crawl4AI, BM25, optional BGE and Groq. Run from this directory:

```bash
conda activate web-env
python -u main.py
```

`main.py` is the stable entry point; `main_v16.py` is a compatibility alias. Ordinary questions and `/web QUESTION` use live web evidence; `/chat QUESTION` is the only direct-chat mode. `/auto` (default) selects a research budget and permits one bounded local repair even when the planner selects Quick. Explicit `/quick` uses one web round and no repair; `/smart` and `/deep` allow up to two/three web rounds and one local repair. `/clear`, `/help`, `exit` work as usual.

Keep your existing `.env` and credentials private. For broader evidence coverage, set `WEB_V16_EVIDENCE_TOKENS=2000` (with `WEB_EVIDENCE_TOKEN_BUDGET=2200`, `WEB_REQUEST_TOKEN_BUDGET=7000`). Existing `WEB_V16_RERANK=adaptive` keeps BM25 for ordinary questions. A successful first pass uses three logical LLM calls; local repair can add two. Token quotas and latency vary. Exact quotes, numerical checks and source references remain mandatory; incomplete verified answers are labelled partial. The review is a model judgment, not proof of truth.

Run `python -m unittest -v test_v16.py` for offline regression tests. Live DDGS/Groq quality and performance must be measured independently. Existing legacy agent and benchmark modules are retained; the older benchmark runner still targets the legacy agent. Do not commit `.env` or private content.
