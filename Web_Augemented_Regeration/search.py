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


async def search_web(query, max_results=5, timelimit=None):
    if timelimit not in (None, "d", "w", "m", "y"):
        raise ValueError("Unsupported time filter")
    # Keep the previously working auto backend by default; override in shell if needed.
    backend = os.getenv('DDGS_BACKEND', 'auto')
    for attempt in range(3):
        try:
            rows = await asyncio.to_thread(lambda: DDGS(timeout=20).text(
                query, max_results=max_results, backend=backend,
                **({"timelimit": timelimit} if timelimit else {})))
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


def merge_recent(unfiltered, recent, limit):
    # One list per logical query: do not double-count it in RRF. Alternate
    # recent and unrestricted hits, retaining older relevant primary sources.
    merged, seen = [], set()
    from itertools import zip_longest
    for pair in zip_longest(unfiltered, recent):
        for row in pair:
            if row is None: continue
            key = url_key(row['url'])
            if key in seen: continue
            seen.add(key); merged.append(row)
            if len(merged)>=limit: return merged
    return merged


async def multi_query_search(queries, max_results=5, timelimit=None):
    ranked_lists, seen = [], set()
    for query in queries:
        key = query_key(query)
        if not key or key in seen:
            continue
        seen.add(key)
        print('Searching:', query)
        rows = await search_web(query, max_results=max_results)
        if timelimit and not ranked_lists:
            recent = await search_web(query, max_results=max_results, timelimit=timelimit)
            rows = merge_recent(rows, recent, max_results * 2)
        ranked_lists.append((query, rows))
    fused = fuse_results(ranked_lists)
    print(f'Unique websites after RRF: {len(fused)}')
    return fused
