"""DDGS search with ranked-list provenance and reciprocal rank fusion."""
import asyncio
import os
from urllib.parse import urljoin, urlsplit, parse_qs
from ddgs import DDGS
from fusion import fuse_results, url_key, query_key


def clean_url(url):
    url = urljoin('https://duckduckgo.com/', url)
    p = urlsplit(url)
    if p.hostname in ('duckduckgo.com', 'www.duckduckgo.com', 'html.duckduckgo.com'):
        target = parse_qs(p.query).get('uddg')
        if target:
            url = target[0]
    return url


async def search_web(query, max_results=5):
    # Keep the previously working auto backend by default; override in shell if needed.
    backend = os.getenv('DDGS_BACKEND', 'auto')
    for attempt in range(3):
        try:
            rows = await asyncio.to_thread(lambda: DDGS(timeout=20).text(
                query, max_results=max_results, backend=backend))
            sources, seen = [], set()
            for row in rows:
                try:
                    url = clean_url(row['href'])
                    key = url_key(url)
                except (KeyError, TypeError, ValueError):
                    continue
                if key in seen:
                    continue
                seen.add(key)
                sources.append({'title':row.get('title') or url, 'url':url,
                                'snippet':row.get('body') or ''})
            if sources:
                return sources
        except Exception as exc:
            print(f'Search attempt {attempt+1} failed: {type(exc).__name__}')
        if attempt<2:
            await asyncio.sleep(2**attempt)
    return []


async def multi_query_search(queries, max_results=5):
    ranked_lists, seen = [], set()
    for query in queries:
        key = query_key(query)
        if not key or key in seen:
            continue
        seen.add(key)
        print('Searching:', query)
        rows = await search_web(query, max_results=max_results)
        ranked_lists.append((query, rows))
    fused = fuse_results(ranked_lists)
    print(f'Unique websites after RRF: {len(fused)}')
    return fused
