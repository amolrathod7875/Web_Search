# Web_Search — A Technical Walkthrough

> Written as a guided lecture: we will walk through *why* each piece exists, *how* it behaves, and *what* mathematics underpins it.

## 1. What this program does

`web_search.py` is an end-to-end pipeline that turns a free-text question into readable, relevant excerpts from the live web:

1. **Search** — ask DuckDuckGo (via `ddgs`) for the top 5 results.
2. **Crawl** — fetch each result page with `crawl4ai` and convert it to Markdown.
3. **Filter** — keep only the passages most relevant to the question using a BM25 content filter.
4. **Present** — print the search snippets, then the filtered page content (first 3000 chars).

The companion `search.py` performs only step 1 (search + print), which is useful for quick experiments.

---

## 2. Part A — Working of Search

### 2.1 The call

```python
results = DDGS(timeout=30).text(query, max_results=5)
```

- `DDGS` is the client from the `ddgs` package (Dux Distributed Global Search).
- `timeout=30` raises the per-engine HTTP timeout from the default (too short for slow backends such as Mojeek) to 30 seconds.
- `text(...)` performs a **text** search (as opposed to `images`, `news`, `videos`).

### 2.2 What happens inside DDGS

DDGS is a **meta-search** engine: it does not own an index. Instead it fans the query out to several independent backends in parallel using a `ThreadPoolExecutor`:

- `brave`, `duckduckgo`, `grokipedia`, `mojeek`, `startpage`, `wikipedia`, `yahoo`

The backend list is **shuffled** on every call, so the order in which engines are tried varies. Results are aggregated into a `ResultsAggregator` (deduplicated by `href`/`url`/`image`), then ranked by a `SimpleFilterRanker`.

### 2.3 Reliability: the retry loop

```python
results = None
for _ in range(5):
    try:
        results = DDGS(timeout=30).text(query, max_results=5)
        if results:
            break
    except Exception:
        results = None
```

Because individual backends can time out or return nothing, the whole call may raise `DDGSException("No results found.")`. The loop re-attempts up to 5 times; if all fail we raise `RuntimeError`.

### 2.4 The relative-URL problem

DDGS sometimes returns `href` values that are **relative redirect paths**:

```
/go/v1/AZ-sbM6X-ll-ayyscAHCW... 
```

These are DuckDuckGo's own redirect wrappers. `crawl4ai` refuses any URL that does not start with `http://`, `https://`, `file://`, or `raw:`, so we normalize:

```python
url = "https://duckduckgo.com" + href if href.startswith("/") else href
```

### 2.5 Search sequence diagram

```mermaid
sequenceDiagram
    participant U as User
    participant P as web_search.py
    participant D as DDGS
    participant E as Engines (Brave, Yahoo, ...)
    participant A as Aggregator/Ranker
    U->>P: query
    P->>D: text(query, max_results=5)
    D->>E: fan-out query (parallel)
    E-->>D: raw results
    D->>A: dedupe + rank
    A-->>D: top 5
    D-->>P: results list
    P->>P: retry if empty/timeout
    P->>P: normalize relative hrefs
```

---

## 3. Part B — Working of Crawl

### 3.1 Configuration

```python
bm25_filter = BM25ContentFilter(user_query=query, bm25_threshold=1.0)
config = CrawlerRunConfig(
    excluded_tags=["nav", "footer", "header"],
    markdown_generator=DefaultMarkdownGenerator(content_filter=bm25_filter),
)
```

- `excluded_tags` strips navigation/footer/header markup before conversion.
- `DefaultMarkdownGenerator` converts HTML to Markdown.
- `BM25ContentFilter` scores each chunk against `user_query` and keeps those above `bm25_threshold`.

### 3.2 The crawl loop

```python
async with AsyncWebCrawler() as crawler:
    for item in results:
        result = await crawler.arun(url=..., config=config)
        if result.success and result.markdown:
            content = result.markdown.fit_markdown
            print(content[:3000])
        else:
            print("Execution failed:", result.error_message)
```

- `AsyncWebCrawler` is an async context manager; `arun` is the coroutine that fetches + scrapes + filters.
- `fit_markdown` holds the BM25-filtered Markdown; we cap output at 3000 characters to keep the terminal readable.

### 3.3 Crawl flowchart

```mermaid
flowchart TD
    A[Search results] --> B[Build BM25 filter + config]
    B --> C[Open AsyncWebCrawler]
    C --> D[For each result]
    D --> E[arun url]
    E --> F{success & markdown?}
    F -- Yes --> G[fit_markdown]
    G --> H{content non-empty?}
    H -- Yes --> I[Print first 3000 chars]
    H -- No --> J[No relevant content]
    F -- No --> K[Print error_message]
    I --> L[Next result]
    J --> L
    K --> L
    L --> D
```

---

## 4. Part C — Working of BM25

BM25 (Best Matching 25) is a probabilistic ranking function. It scores a document $D$ against a query $Q$ by summing, over each query term $q_i$, the term's IDF weight times a saturated, length-normalized term-frequency factor.

### 4.1 Formula

$$\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D)\,(k_1 + 1)}{f(q_i, D) + k_1\left(1 - b + b\,\frac{|D|}{\text{avgdl}}\right)}$$

with

$$\text{IDF}(q_i) = \log\!\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

### 4.2 Symbol glossary

| Symbol | Meaning |
|---|---|
| $f(q_i, D)$ | Raw frequency of term $q_i$ in document $D$ |
| $|D|$ | Length (token count) of document $D$ |
| $\text{avgdl}$ | Average document length in the corpus |
| $N$ | Total number of documents in the corpus |
| $n(q_i)$ | Number of documents containing $q_i$ |
| $k_1$ | Term-frequency saturation (typical 1.2–2.0) |
| $b$ | Length normalization (0 = none, 1 = full) |

### 4.3 Why BM25 behaves well

- **IDF** down-weights common words ("the", "is") and up-weights rare, informative terms.
- **Saturation** ($k_1$): doubling a term's frequency does not double its score — repeated mentions stop helping after a point.
- **Length normalization** ($b$): long documents are not unfairly favored just because they contain more words.

### 4.4 In this codebase

`BM25ContentFilter(user_query=query, bm25_threshold=1.0)` treats the user query as the query $Q$ and each crawled page (chunked internally) as documents $D$. Chunks scoring above the threshold are retained in `fit_markdown`.

---

## 5. Part D — Entire Architecture

```mermaid
flowchart LR
    subgraph Search
        U[User Query] --> Q[DDGS.text]
        Q --> E[Backends<br/>Brave, Yahoo, ...]
        E --> Agg[Aggregator + Ranker]
        Agg --> R[Top 5 Results]
        R --> Retry{Empty?}
        Retry -- yes --> Q
        Retry -- no --> Norm[Normalize hrefs]
    end
    subgraph Crawl
        Norm --> Cfg[Build CrawlerRunConfig<br/>excluded tags + BM25]
        Cfg --> Crawler[AsyncWebCrawler]
        Crawler --> Loop[For each URL]
        Loop --> Arun[arun]
        Arun --> Ok{success?}
        Ok -- yes --> FM[fit_markdown]
        FM --> Out[Print 3000 chars]
        Ok -- no --> Err[Print error]
    end
    Out --> Done[Done]
    Err --> Done
```

### 5.1 Data flow summary

```
stdin query
   │
   ▼
DDGS (meta-search, parallel backends, retry, normalize hrefs)
   │
   ▼
list[{title, href, body}]  (≤5)
   │
   ▼
CrawlerRunConfig (excluded tags + BM25ContentFilter)
   │
   ▼
AsyncWebCrawler.arun(url) per result
   │
   ▼
result.markdown.fit_markdown  →  print first 3000 chars
```

### 5.2 Failure modes & mitigations

| Failure | Mitigation |
|---|---|
| Backend timeout (Mojeek) | `timeout=30` + 5 retries |
| Empty result set | retry loop raises only after 5 attempts |
| Relative `/go/v1/...` hrefs | prefix with `https://duckduckgo.com` |
| Anti-bot / bad URL | caught per-item, printed, loop continues |
| Empty filtered content | prints "No relevant Content Found" |

---

## 6. Running it

```bash
conda activate web-env
python web_search.py
# Enter your Question : Retrieval Augmented Generation RAG in Artificial Intelligence
```

For search-only:

```bash
python search.py
```
EOF
echo done