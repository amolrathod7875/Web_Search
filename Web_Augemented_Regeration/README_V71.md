# V7.1 — accuracy fixes

This local upgrade targets the GitHub V7 project audited on 24 December 2026. It replaces only `llm.py`, `verification.py`, `agent.py` and adds `test_accuracy.py`. No GitHub changes have been made. Keep all other modules and `.env` unchanged. No new dependencies.

Before copying, check `git status` and back up or commit any existing local changes you want to retain. Extract the ZIP and copy the four Python files into `Web_Augemented_Regeration/`, replacing the three existing modules. Review the changes with `git diff`.

From that directory:

```bash
python -m unittest -v test_accuracy.py test_v7.py
python main.py
```

Try `/web Explain Agentic AI`, `/web Compare the latest Python and Java releases`, and `/deep` followed by a multi-part web question. Check that claims and citations are supported and that research does not stop when important evidence is missing. `PARTIAL` means a separately model-checked incomplete answer, not a complete answer or a guarantee of truth. `ERROR` still fails closed. The final partial attempt adds up to two LLM calls after research stops.

After reviewing and testing, commit using your local Git identity:

```bash
git add llm.py verification.py agent.py test_accuracy.py
git diff --cached
git commit -m "Fix multi-source evidence and research completeness"
git push origin main
```

Offline checks: 10 new regression tests and 8 existing V7 tests passed in a local harness with mocked LLM/search/crawler dependencies and a local reproduction of the existing citations module. No live provider accuracy has been measured. V7.1 does not yet implement query decomposition, RRF, semantic reranking, structured date extraction, independent verification, hard research deadlines or accuracy benchmarking; these remain future work.
