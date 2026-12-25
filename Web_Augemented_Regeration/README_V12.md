# V12 — Claim-level factual verification

Apply after V11. This patch is built from our previous local upgrade files, not a fresh checkout of your worktree. Back up and review local changes before replacing files. No new Python dependencies. Keep your V10 model dependencies and all other files.

## Files
- New `claims.py`: atomic claim auditing, exact excerpt/quote validation, source and passage mapping, numeric literal guard, optional separate Groq model.
- Replace `evidence.py`: store selected passage text alongside stable source-local passage IDs and scores.
- Replace `llm.py`: request citations adjacent to factual lines and directly supported numeric notation.
- Replace `verification.py`: retain whole-answer relevance, coverage, temporal and factual verification, then require a claim audit on PASS and PARTIAL. Failed audits request repair or fail closed; the existing agent can search again after unsuccessful repair. A verifier API or malformed-output error is an ERROR, not a successful verification.
- Replace `agent.py`: return the most recent claim audit for diagnostics (on failure it may correspond to a rejected draft; do not interpret it as the final answer's claims).
- Replace `evaluation.py`: record the audit in benchmark JSONL alongside existing results. Do not publish raw evidence logs, private queries or secrets.
- Replace `test_accuracy.py`: adapt two existing mocked verifier fixtures to the added second verification call; preserve previous assertions and tests.
- New `test_v12.py`: 18 regression tests.

## How it works

1. Generate a draft from V11 evidence.
2. Check citation syntax and perform existing whole-answer verification.
3. On PASS/PARTIAL, split every nonempty answer line into an audit unit; attach a standalone citation line to the previous unit. Each unit receives a stable integer ID. Audit every unit in batches of eight (maximum 80 units). Do not silently truncate answers above that limit; ask for a concise rewrite instead.
4. The claim auditor extracts material atomic assertions and judges SUPPORTED / CONTRADICTED / INSUFFICIENT against actual passages, preserving scope, qualifiers, negation, numbers and temporal applicability. The auditor sees all selected passages and the full draft for context. It must map supported claims to literal answer excerpts and exact contiguous evidence quotes.
5. Python verifies IDs, unit coverage, cited-source membership, passage membership, literal quotes (whitespace normalization only), unused citations and numerical literals. The numeric check is deliberately conservative: common thousands separators and decimal notation are normalized, but equivalent units, spelled-out numbers, alternative date notation, rounding and computed quantities are not reliably recognized. Prefer directly supported numbers and notation; do not assume matching numbers prove correct units, dates, or context.
6. Both gates must pass, including for final partial answers. A failed audit is forwarded to the existing bounded correction loop. If repair still fails, the agent can search again subject to its existing research budget. API or parsing failures fail closed.

## Run

```bash
python -m unittest -v test_v12.py test_v11.py test_v10.py test_v9.py test_evaluation.py test_accuracy.py test_v7.py
python main.py
```

By default, the new auditor uses the same `GROQ_MODEL` as the answer generator. Optionally set `WEB_VERIFIER_MODEL` to another available Groq chat model supporting JSON object mode and the configured output/context limits. No alternate model is selected automatically. Check availability in your own Groq account. The alternate model is used only for claim auditing, not the initial whole-answer verification. Separate model judgments reduce some correlated errors but are not independent ground truth.

```bash
python evaluation.py run --version v12 --rounds 2 --limit 3 --timeout 300 --output benchmarks/v12_smoke.jsonl
python evaluation.py review --run benchmarks/v12_smoke.jsonl --output benchmarks/v12_smoke_review.csv
```

Compare against a V11 baseline with matching settings and independently reviewed claims. New audit calls add latency and token consumption (one call per up to eight lines, maximum ten audit calls per draft). Use fresh output filenames for full runs. Audit outputs are diagnostics, not human-verified labels.

## Limitations
The model still decides entailment, completeness of atomic claim extraction, contextual equivalence, credibility and temporal applicability. Python checks exact excerpts, citations and numeric literals, not truth. A real quote can be irrelevant, wrong or misleading, and a model can omit nonnumeric uncited claims or misclassify them. Conservative line-level citation and literal-number checks can reject valid answers, including multi-line formatting or transformed values. This is not a prompt-injection security boundary. Audit failures on malformed model outputs or limits can reduce answer availability. No live Groq, DDGS, Crawl4AI, BGE inference or second-model tests were run. Offline tests use mocks and a local reproduction of the previously reviewed citations.py. The original V7.1 test fixture was adapted to reflect the new call; the core existing assertions remain.

## Commit locally after review

```bash
git add claims.py evidence.py llm.py verification.py agent.py evaluation.py test_accuracy.py test_v12.py README_V12.md
git diff --cached
git commit -m "Add claim-level evidence verification and citation entailment checks"
git push origin main
```

No GitHub writes were performed while preparing this upgrade.
