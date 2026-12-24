# V10 — Semantic evidence intelligence

Apply after V9 and V7.1. Back up local changes; replace `agent.py`, `crawl.py`, `evidence.py`; add `reranker.py`, `test_v10.py`, `requirements-v10.txt` and this README. Other modules are unchanged. No remote commits are needed.

## Install and run

```bash
python -m pip install -r requirements-v10.txt
python -m unittest -v test_v10.py test_v9.py test_accuracy.py test_v7.py test_evaluation.py
WEB_RERANKER=bge WEB_RERANKER_DEVICE=cpu python main.py
```

Optional CUDA, only with a compatible PyTorch/CUDA installation:

```bash
WEB_RERANKER=bge WEB_RERANKER_DEVICE=cuda:0 python main.py
```

The first BGE request downloads model weights if not cached. This is a substantial model; CPU execution can be slow and memory usage depends on the platform. Model loading is lazy and cached within a process. GPU uses FP16; CPU uses FP32. The default is BGE with CPU, and any scoring or loading failure logs a BM25 fallback. For a lexical-only run set `WEB_RERANKER=off`. For optional custom weights set `WEB_RERANKER_MODEL` to a compatible FlagReranker model. Set environment variables before launching the process. The model scores question/passage pairs locally; no vector storage or persistent document ingestion is introduced. Model card: https://huggingface.co/BAAI/bge-reranker-v2-m3 . Crawl Markdown docs: https://docs.crawl4ai.com/core/markdown-generation/ .

## Ranking design

- Remove the query-dependent Crawl4AI content filter so downstream ranking considers raw Markdown from the cleaned HTML, falling back to fit Markdown if needed.
- Split into contiguous passages of up to 160 whitespace-delimited words with 30-word overlap, preserving original Markdown line breaks where possible.
- Rank across each actual V9 search query (up to 10 distinct queries including the original), rather than concatenating them into one long query. Shortlist at most 48 passages with per-query and per-source coverage, including samples from zero-keyword-match pages.
- Score at most 480 query/passage pairs per selection with BGE. The score is a sigmoid-normalized relevance score, NOT a calibrated probability of truth. Initial heuristic: semantic-only candidates require a score of at least .5; rank by .8 semantic score + .2 lexical rank bonus, use max across queries and reserve slots across facets. These weights/thresholds are not benchmark-optimized.
- Select up to 15 passages, no more than 3 per source, exact normalized duplicates removed; preserve distinct numeric statements. Store passage IDs and score metadata while keeping the existing source-ID citation schema. Model verification is still required. Source-level authority and event dates are V11 work.
- Run synchronous model inference in an asyncio worker thread. Timeout cancellation does not forcibly terminate a running thread. Full-page Markdown can be noisy, and the bounded shortlist can still miss relevant passages.

## Controlled evaluation

Run the same cases and settings, and compare against the V9 baseline if available. Example smoke runs:

```bash
WEB_RERANKER=off python evaluation.py run --version v10_bm25 --rounds 2 --limit 3 --timeout 300 --output benchmarks/v10_bm25_smoke.jsonl
WEB_RERANKER=bge WEB_RERANKER_DEVICE=cpu python evaluation.py run --version v10_bge --rounds 2 --limit 3 --timeout 300 --output benchmarks/v10_bge_smoke.jsonl
```

Check logs and `evidence_backend` in saved evidence to ensure the semantic run did not silently become a lexical-only run. Remove `--limit 3` and use distinct output paths for the full benchmark. Use the V8 review/report commands to measure factual correctness, completeness, citation support, and latency. Run variants close together because live search results can change. A controlled retrieval ablation on frozen passages is preferable for isolating reranker impact. No live model weights, DDGS, Crawl4AI or Groq calls were executed in the authoring environment. 15 new offline tests passed; all 54 combined tests passed against the prior local fixture (including a reproduction of citations.py), with external services mocked. Do not interpret tests as factual accuracy scores.

## Commit locally

```bash
git add agent.py crawl.py evidence.py reranker.py test_v10.py requirements-v10.txt README_V10.md
git diff --cached
git commit -m "Add semantic evidence reranking and multi-query passage selection"
git push origin main
```
