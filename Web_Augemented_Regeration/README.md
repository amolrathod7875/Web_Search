# AI Web Search Engine V7 — upgrade files

Copy `memory.py`, `router.py`, `chat.py` and `main.py` into the existing working V6 project, replacing only `main.py`. Keep your existing V6 `agent.py`, `query.py`, `search.py`, `ranking.py`, `crawl.py`, `evidence.py`, `llm.py`, `verification.py`, `citations.py` and `.env`.

Run `python main.py` in your existing web-env environment. No additional dependencies are required beyond V6. The files reuse `llm.client` (AsyncGroq) and `llm.MODEL`.

Commands:
- `/auto`: automatic research budget (default).
- `/quick`, `/smart`, `/deep`: cap web research at 1, 2 or 3 rounds respectively. This does not force web search.
- `/web QUESTION`: request web research.
- `/chat QUESTION`: direct chat without web search.
- `/clear`: clear in-process session memory.
- `/help`: show commands.
- `exit`: end the session.

Memory keeps at most 6 recent complete question-answer pairs within a 30,000-character history budget. An oversized newest turn may leave no history in the prompt. Verified web answers retain their source ID-to-URL mapping in memory. No history is written to disk by these new files. The history is sent to Groq for routing and direct chat; don't enter secrets or confidential information. The router tries to exclude personal information from external search queries, but a prompt is not a reliable privacy boundary. Before public deployment, implement URL/redirect and network restrictions, privacy filtering, timeouts, prompt-injection safeguards, and an independent evaluation suite.

Direct chat streams answer tokens. Research answers appear only after the V6 verification loop finishes. A V6 PASS means model-assessed evidence support, not guaranteed truth. V7 cannot guarantee query resolution or route accuracy. Existing search retries may exceed logical query budgets. No hard end-to-end deadline is introduced.

Run offline mocked tests with `python -m unittest -v test_v7.py`. These tests check orchestration and parsing, not live model correctness. All eight tests passed in the authoring environment; live Groq, DDGS and Crawl4AI have not been tested there.
