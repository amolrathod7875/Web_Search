# V8 — Accuracy benchmark

Add `evaluation.py`, `benchmark_questions.json`, `test_evaluation.py` and this README to your existing V7.1 project. No existing research files are replaced. No new dependencies. The evaluator uses `agent.run_agent(query, max_rounds=...)` and `router.route_message(question, history, forced_route)`.

## Run the benchmark

From `Web_Augemented_Regeration/` in your existing environment:

```bash
python -m unittest -v test_evaluation.py
python evaluation.py run --version v71 --rounds 2 --limit 3 --output benchmarks/v71_smoke.jsonl
python evaluation.py report --run benchmarks/v71_smoke.jsonl
```

Full baseline (100 questions; consumes live API quota):

```bash
python evaluation.py run --version v71 --rounds 2 --output benchmarks/v71.jsonl
python evaluation.py review --run benchmarks/v71.jsonl --output benchmarks/v71_review.csv
```

Use the exact same command to resume a completed or interrupted run. It skips saved IDs, including errors/timeouts. Use a fresh filename to retry or change settings. Keep runs sequential, not multiple writers to the same file. Each result logs the answer, selected evidence, IDs, resolved query, timings, research rounds, verification status and errors. The manifest records the dataset hash, requested research budget and version label (manually supplied). `--category current`, `--limit`, `--pause`, `--timeout` are optional. Timeout defaults to 180s per case and pause to 2s; cancellation may not immediately terminate underlying threads or external work. The timeout is not a production network security boundary.

## Independent review

Open the generated CSV locally in a spreadsheet editor as text (do not enable formulas from untrusted answer text), or edit as CSV. Use the run JSONL's evidence and open independently checked reference sources. Reference hints are suggested starting points, not independently verified gold citations. For changing facts, verify at the recorded run date, including effective dates and version scope. Save source URLs and reasoning in `notes`. Do not use the model's PASS as a correctness label. Do not send review criteria or expected facts into the generation pipeline. Most cases force web research to isolate search quality; only four clarification cases and five fixed-history follow-up cases test actual router decisions. This is not a general routing benchmark. The 100 cases are a development set, not a held-out or statistically representative benchmark.

For each applicable question, assign:

- `intent`: 2 = correct interpretation, 1 = partly, 0 = wrong. Clarification cases: correct clarification gets 2; unjustified guess gets 0.
- `correctness`: 2 = correct with no material factual errors, 1 = partly correct/minor errors, 0 = materially wrong or no usable answer. For expected clarification, score whether clarification is appropriate.
- `completeness`: 2 = all required aspects answered, 1 = partial, 0 = missing or no answer. Expected clarification is complete when essential ambiguity is addressed.
- `freshness`: same 0–2 scale; only cases with `freshness: true` in the JSON dataset. Blank otherwise. If evidence cannot establish current facts, score 0 or 1 according to the quality of the answer, not PASS by default.
- `factual_claims`: number of independently checkable factual claims in answer; `supported_claims`: count supported by retrieved evidence (not just true by coincidence); `cited_claims`: count with citations attached. Count each claim once. Zero for no claims, including an appropriate clarification.
- `citation_instances`: count of claim–citation links assessed; `correct_citations`: count that genuinely support the associated claim. A single source cited for two different claims counts twice. Use zero if no citations.
- `reviewed_sources`: number of selected evidence sources reviewed; `relevant_sources`: number relevant to original intent.
- Leave unreviewed fields blank, not zero. Review errors and refusals too; excluding failures will inflate quality scores. Report review coverage and model PASS separately. `unsupported_claim_rate` is 1 minus the evidence support rate among counted claims, not a proof that every unsupported claim is false.

```bash
python evaluation.py report --run benchmarks/v71.jsonl --review benchmarks/v71_review.csv --output benchmarks/v71_summary.json
```

The report returns percentages and numerator/denominator, latency median/p95, status breakdown and scores by category. No independent human accuracy is reported until the review is completed. Scores use points earned / possible, not percent of fully correct answers. Citation-ID integrity is syntactic only. Review counts and 0–2 scores are checked for valid ranges. For later versions run the identical cases, budget, timeout and comparable environment; compare matched cases and record model versions, dependency versions, run dates and reviewer disagreements. For current facts recheck reference answers at each run date. Use a separate unseen test set before final claims about accuracy.

## Commit locally

Do not commit raw evidence, secrets, or benchmark logs. Put `benchmarks/` in `.gitignore` if desired. Review the diff and commit with your own Git identity:

```bash
git add evaluation.py benchmark_questions.json test_evaluation.py README_V8.md
git diff --cached
git commit -m "Add web search accuracy benchmark and review framework"
git push origin main
```

No frontend or GitHub remote changes are made by the upgrade. The runner has been tested with mock responses only; live baseline scores require your environment and independent review.
