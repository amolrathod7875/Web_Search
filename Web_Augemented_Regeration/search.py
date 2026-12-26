"""DDGS search with ranked-list provenance and reciprocal rank fusion."""
import asyncio
import os
import time
from collections import Counter
from ddgs import DDGS
from fusion import fuse_results, url_key, query_key
from web_urls import result_url


# Explicit requests are restricted to the two backends supported by the
# latest live logs. DDGS itself controls its internal engine dispatch.
ALLOWED_BACKENDS = ('bing', 'google')


def configured_backends():
    primary = os.getenv('DDGS_BACKEND', 'bing').strip().lower()
    if primary not in ALLOWED_BACKENDS:
        primary = 'bing'
    other = next(b for b in ALLOWED_BACKENDS if b != primary)
    fallback = os.getenv('DDGS_FALLBACK_BACKENDS', other)
    requested = [x.strip().lower() for x in fallback.split(',')]
    return list(dict.fromkeys([primary, *(x for x in requested if x in ALLOWED_BACKENDS)]))


async def search_web(query, max_results=5, timelimit=None):
    if timelimit not in (None, 'd', 'w', 'm', 'y'):
        raise ValueError('Unsupported time filter')
    if max_results <= 0:
        return []
    backends = configured_backends()
    sources, seen = [], set()
    for backend in backends:
        rejected = Counter()
        started = time.perf_counter()
        before = len(sources)
        try:
            rows = await asyncio.to_thread(lambda: DDGS(timeout=20).text(
                query, max_results=min(max_results * 2, 20) if max_results <= 20 else max_results, backend=backend,
                **({'timelimit':timelimit} if timelimit else {})))
            for row in rows:
                try:
                    url = result_url(row)
                    key = url_key(url)
                except (KeyError, TypeError, ValueError) as exc:
                    rejected[str(exc)] += 1
                    continue
                if key in seen:
                    continue
                seen.add(key)
                sources.append({'title':row.get('title') or url, 'url':url,
                                'snippet':row.get('body') or '', 'search_backend':backend})
                if len(sources) >= max_results:
                    break
            print(f'DDGS backend {backend}: {len(sources)-before} new usable URLs; {len(sources)} usable unique URLs accumulated; {sum(rejected.values())} invalid/redirect results skipped | {time.perf_counter()-started:.2f}s')
            if rejected:
                print('  Rejections:', '; '.join(f'{reason}: {n}' for reason,n in rejected.items()))
            if len(sources) >= max_results:
                return sources
        except Exception as exc:
            print(f'DDGS backend {backend} failed: {type(exc).__name__} | {time.perf_counter()-started:.2f}s')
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
