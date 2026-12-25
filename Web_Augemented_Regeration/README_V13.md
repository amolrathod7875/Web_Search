# V13 — Research coverage and contradiction resolution

Apply after V12. This upgrade uses the previous local V12 files, not a fresh checkout of your worktree. Review local changes before replacing files. No new dependencies. Keep all V10 model dependencies and previous modules.

## Files
- New `research_coverage.py`: objective planning, per-objective coverage audit, exact evidence and answer-unit validation, conflict retention.
- Replace `agent.py`: require V12 verification plus complete coverage before a full PASS; prioritize gaps, validate follow-up queries against the original question, preserve up to six conflicting passages between rounds, and separately audit the final partial answer. Expose objective and coverage history in the result.
- Replace `evaluation.py`: record research objectives and coverage history in benchmark JSONL.
- Replace `test_accuracy.py`: adapt the existing mocked agent tests to stub the new planning and coverage calls. Existing assertions remain.
- New `test_v13.py`: objective validation and agent integration tests.

## Coverage and search loop
The full original question is always objective 1. The model may identify up to seven additional specific requirements, independent of the initial search-query budget. If planning fails, fall back to the full question and any validated search-planner labels. Every objective is evaluated again against the current answer and selected passages, with COVERED, PARTIAL, MISSING or CONFLICTING status. The model must identify missing material requirements even in the overall question record. Supported records require actual answer-unit IDs, citations and exact passage quotes. Conflict records require at least two distinct passages and distinct quotes. Python validates the structure and text, not whether the quoted evidence actually entails or contradicts a claim.

On a V12 PASS, evaluate the corrected answer; on an unsuccessful V12 verification, audit the original draft as a diagnostic only. Neither a diagnostic coverage record nor an unverified draft can authorize publication. Coverage audit failures fail closed. Follow-up planning receives the unresolved objective descriptions and reasons first, with conflicts prioritized. Proposed follow-up queries pass the existing query-plan validator before searching; if no useful accepted queries remain, stop. The maximum of three research rounds and existing V9/V11 search budgets are unchanged. In subsequent rounds retain up to six exact conflicting passages from the prior selection, in addition to the normal 15-passage budget. This can exceed the usual per-source limit, intentionally. It does not ensure all contradictions are discovered or all retained passages remain pinned if the model stops flagging them.

At budget exhaustion, V12's verified partial-answer path must still pass the V13 structural audit and have a meaningful supported subset. A partial answer is labeled explicitly, with unresolved specific objectives shown separately as requirements (not assertions of fact). A verifier or coverage API failure is not a PASS. All research state is session-local. Coverage history can contain reports for rejected drafts, and benchmark logs can contain user queries and source text; keep them private.

## Run
```bash
conda activate web-env
python -m unittest -v test_v13.py test_v12.py test_v11.py test_v10.py test_v9.py test_evaluation.py test_accuracy.py test_v7.py
python main.py
```

Example terminal sequence:
```
/deep
/web Compare Python and Java for AI development, numerical computing, deployment and current library support.
```

Benchmark:
```bash
python evaluation.py run --version v13 --rounds 2 --limit 3 --timeout 300 --output benchmarks/v13_smoke.jsonl
python evaluation.py review --run benchmarks/v13_smoke.jsonl --output benchmarks/v13_smoke_review.csv
```
Compare with V12 using the same questions, research budget, model configuration, and independent reference criteria. Use fresh output paths for full runs. Live search results vary over time. For controlled ablations use identical captured evidence when possible. Coverage percentages are model-assessed diagnostics, not measured factual accuracy.

## Limitations
Additional objective planning and coverage audit calls increase latency and tokens. Follow-up validation adds a call when the planner proposes queries. The model can miss a requirement, misjudge scope or conflicts, or incorrectly treat a relevant quote as supporting an objective. Deterministic checks are traceability checks only. The selected evidence may itself omit relevant conflicting sources. More conservative verification can reduce completion rate. No live Groq, DDGS, Crawl4AI or BGE inference was run; tests use mocked external services and the previous local project fixture, including a local reproduction of citations.py. A separate unseen benchmark and independently reviewed accuracy results are required before claiming improved accuracy.

## Commit locally after review
```bash
git add research_coverage.py agent.py evaluation.py test_accuracy.py test_v13.py README_V13.md
git diff --cached
git commit -m "Add research objective coverage and contradiction tracking"
git push origin main
```
No GitHub writes were performed while preparing this upgrade.
