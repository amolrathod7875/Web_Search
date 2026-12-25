"""DDGS search with ranked-list provenance and reciprocal rank fusion."""
import asyncio
import os
from ddgs import DDGS
from fusion import fuse_results, url_key, query_key
from web_urls import clean_url, is_search_wrapper


async def search_web(query, max_results=5, timelimit=None):
    if timelimit not in (None, 'd', 'w', 'm', 'y'):
        raise ValueError('Unsupported time filter')
    if max_results <= 0:
        return []
    primary = os.getenv('DDGS_BACKEND', 'auto').strip() or 'auto'
    fallback = os.getenv('DDGS_FALLBACK_BACKENDS', 'google,bing,brave')
    backends = list(dict.fromkeys([primary, *(x.strip() for x in fallback.split(',') if x.strip())]))[:4]
    sources, seen = [], set()
    for backend in backends:
        rejected = 0
        try:
            rows = await asyncio.to_thread(lambda: DDGS(timeout=20).text(
                query, max_results=max_results, backend=backend,
                **({'timelimit':timelimit} if timelimit else {})))
            for row in rows:
                try:
                    url = clean_url(row['href'])
                    key = url_key(url)
                except (KeyError, TypeError, ValueError):
                    rejected += 1
                    continue
                if key in seen:
                    continue
                seen.add(key)
                sources.append({'title':row.get('title') or url, 'url':url,
                                'snippet':row.get('body') or '', 'search_backend':backend})
                if len(sources) >= max_results:
                    break
            print(f'DDGS backend {backend}: {len(sources)} usable unique URLs accumulated; {rejected} invalid/redirect results skipped')
            if len(sources) >= max_results or (sources and not rejected):
                return sources
        except Exception as exc:
            print(f'DDGS backend {backend} failed: {type(exc).__name__}')
    return sources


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
