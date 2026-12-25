# V15 — Controlled evidence replay

Accuracy-first experiment, not another production agent layer. Requires V12+ evidence.py/reranker.py and the V11+ search and crawler interfaces; intended to run with the V14 project. No new dependencies beyond the optional V10 BGE stack. No changes to the agent, UI, GitHub, or normal chat behavior.

## Install
Copy `replay_v15.py` and `test_v15.py` to your project. Keep all V14 modules. Run `python -m unittest -v test_v15.py`. The tests use synthetic evidence and mock BGE scores; no live accuracy claim is made.

## Experiment
In your active `web-env`, capture a single question using explicit search queries. This intentionally bypasses LLM planning and site-quality ranking: it takes the top RRF results, crawls them once, and stores their cleaned content and metadata. It measures passage selection, not end-to-end agent accuracy. Capture only public, non-sensitive material; crawl only in a restricted local environment. Do not deploy the experimental crawler as a public service. Existing URL/redirect security limitations still apply.

```bash
python replay_v15.py capture \
  --question "Compare BM25 and cross-encoder reranking" \
  --search-query "BM25 lexical information retrieval" \
  --search-query "cross encoder reranking relevance" \
  --pages 10 --output benchmarks/replay/case01.json

WEB_RERANKER_DEVICE=cpu python replay_v15.py compare \
  --snapshot benchmarks/replay/case01.json \
  --output benchmarks/replay/case01_comparison.json

python replay_v15.py review \
  --experiment benchmarks/replay/case01_comparison.json \
  --output benchmarks/replay/case01_review.csv
```

The compare command runs the actual installed V12+ evidence selector twice, toggling only WEB_RERANKER. It uses a frozen question, queries, source text, source IDs and evidence limits. The script validates selected passage IDs and texts against the snapshot and rejects silent semantic fallback. A hybrid run with no selected passages is rejected because the current selector does not expose its backend in that case. BGE inference may need model download, adequate RAM/GPU memory and existing dependencies. Ranking time may include cold model loading. Both modes retain the default production ranking algorithms and their respective eligibility rules; this is a comparison of configured selection methods, not a single-weight experiment. SHA-256 fingerprints detect accidental file edits, not malicious rewriting by a party who can recompute hashes.

## Independent review
Open the CSV with a trusted plain-text CSV editor (untrusted webpages can contain dangerous spreadsheet formula strings). The exporter prefixes common formula-like cells with an apostrophe as a precaution. Edit only `grade` and `notes`, preserving the exact other columns. The review contains the union of selected passages, in shuffled order without ranking-method membership. Score each passage against the original question:

- 0: irrelevant, wrong entity/scope or not useful as evidence.
- 1: partly relevant, background or supports only a minor requirement.
- 2: directly useful for an important requirement.

Assess relevance, not truth. Independently verify facts and source authority separately using V14. For temporal questions, evaluate applicability as of the snapshot time; do not treat replayed pages as current on later dates. Review every row, including duplicates in different source IDs. Do not look at method membership before grading.

```bash
python replay_v15.py report \
  --experiment benchmarks/replay/case01_comparison.json \
  --review benchmarks/replay/case01_review.csv \
  --output benchmarks/replay/case01_report.json
```

The report gives selected-passage precision, grade-2 fraction, mean grade, pooled recall, unique source counts, overlap, method-exclusive relevant passages and timing. Pooled recall denominator = relevant passages found in the union of the two selected sets, not all relevant passages in the snapshot or web. Metrics with zero denominators are null. No nDCG/MRR is reported because the production selector returns evidence grouped by source, not a single reliable ranked order. A complete review is required; missing labels are never counted as zero. One case is descriptive; repeat on diverse development questions, then use V14 for independent full-answer review. No accuracy gain should be claimed until actual reviewed results exist.

## Local-only data
Keep captures, evidence and review files under `benchmarks/` outside Git tracking. They may contain copyrighted or sensitive content from webpages. Do not publish raw snapshots. Outputs are create-only; choose a fresh filename for a new experiment. No API key or full environment is recorded. The replay code records local evidence/reranker file hashes and selected model/device names. It does not guarantee deterministic model inference across hardware or package versions. No vector database or document ingestion is introduced to the application.

## Commit
Review and commit only code, tests and README with your own Git identity. No remote repository changes were made in preparing this patch.
