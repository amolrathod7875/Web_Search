"""DDGS search with ranked-list provenance and reciprocal rank fusion."""
import asyncio
import os
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import math
from ddgs import DDGS
from fusion import fuse_results, url_key, query_key
from web_urls import result_url


# Preference order is provisional, not a measured ranking. Never submit a
# backend that is absent from the installed DDGS text-engine registry.
GENERAL_PREFERENCE = ('yahoo', 'startpage', 'brave', 'duckduckgo', 'mojeek', 'google', 'bing', 'yandex')


def registered_backends():
    """Read the installed registry; fail closed if the library changes its API."""
    try:
        from ddgs.ddgs import ENGINES
        engines = ENGINES['text']
    except (ImportError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError('Cannot inspect DDGS text-engine registry. Check installed ddgs version.') from exc
    if not isinstance(engines, Mapping) or not engines:
        raise RuntimeError('DDGS text-engine registry is unavailable or empty.')
    return tuple(sorted(k for k, engine in engines.items() if isinstance(k, str) and k and engine is not None))


def default_backends(available):
    return [name for name in GENERAL_PREFERENCE if name in available][:2]
# DDGS performs blocking IO. Limit workers globally; a timed-out worker may
# finish later but cannot publish results or spawn unbounded new workers.
_SEARCH_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix='ddgs')


def seconds(name, default, lower, upper):
    try:
        n = float(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f'{name} must be a number') from None
    if not math.isfinite(n) or not lower <= n <= upper:
        raise ValueError(f'{name} must be between {lower} and {upper}')
    return n


def search_stage_budget():
    return seconds('DDGS_STAGE_TIMEOUT', 15, 1, 60)



def configured_backends():
    available = registered_backends()
    defaults = default_backends(available)
    primary = os.getenv('DDGS_BACKEND')
    primary = primary.strip().lower() if primary is not None else (defaults[0] if defaults else '')
    fallback = os.getenv('DDGS_FALLBACK_BACKENDS')
    if fallback is None:
        fallback = ','.join(name for name in defaults if name != primary) if primary in defaults else ','.join(defaults[:1])
    requested = list(dict.fromkeys(x.strip().lower() for x in [primary, *fallback.split(',')] if x.strip()))
    enabled = [name for name in requested if name in available and name not in ('auto', 'all')]
    skipped = [name for name in requested if name not in enabled]
    if skipped:
        print('DDGS skipping unregistered/automatic selectors:', ', '.join(skipped))
    if not enabled:
        raise ValueError('No configured DDGS text backend is registered. Available: '+', '.join(available)+'. Update DDGS_BACKEND and DDGS_FALLBACK_BACKENDS.')
    return enabled


async def search_web(query, max_results=5, timelimit=None, *, deadline=None):
    if timelimit not in (None, 'd', 'w', 'm', 'y'):
        raise ValueError('Unsupported time filter')
    if max_results <= 0:
        return []
    loop = asyncio.get_running_loop()
    if deadline is None:
        deadline = loop.time() + search_stage_budget()
    attempt_timeout = seconds('DDGS_TIMEOUT', 5, 1, 20)
    backends = configured_backends()
    sources, seen = [], set()
    for backend in backends:
        remaining = deadline - loop.time()
        if remaining <= 0:
            print('DDGS search deadline reached; keeping completed results.')
            break
        rejected = Counter()
        started = time.perf_counter()
        before = len(sources)
        try:
            # Bind backend/query values before scheduling. The coroutine returns
            # on the deadline even if DDGS ignores its internal network timeout.
            def fetch(backend=backend):
                return DDGS(timeout=max(1, int(attempt_timeout))).text(
                    query, max_results=min(max_results * 2, 20) if max_results <= 20 else max_results,
                    backend=backend, **({'timelimit':timelimit} if timelimit else {}))
            rows = await asyncio.wait_for(loop.run_in_executor(_SEARCH_POOL, fetch),
                                          timeout=min(remaining, attempt_timeout+1))
            for row in rows or ():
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
            print(f'DDGS requested backend {backend}: {len(sources)-before} new usable URLs; {len(sources)} usable unique URLs accumulated; {sum(rejected.values())} invalid/redirect results skipped | {time.perf_counter()-started:.2f}s')
            if rejected:
                print('  Rejections:', '; '.join(f'{reason}: {n}' for reason,n in rejected.items()))
            if len(sources) >= max_results:
                return sources
        except asyncio.TimeoutError:
            print(f'DDGS requested backend {backend}: attempt deadline reached | {time.perf_counter()-started:.2f}s')
        except Exception as exc:
            print(f'DDGS requested backend {backend} failed: {type(exc).__name__} | {time.perf_counter()-started:.2f}s')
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


async def multi_query_search(queries, max_results=5, timelimit=None, *, stage_timeout=None):
    # Concurrent logical queries, with a single wall-clock deadline per stage.
    # A separate recent-search task preserves time-sensitive coverage without
    # counting the same logical query twice in RRF.
    loop = asyncio.get_running_loop()
    budget = search_stage_budget() if stage_timeout is None else max(0, min(search_stage_budget(), stage_timeout))
    if budget <= 0:
        return []
    deadline = loop.time() + budget
    unique, seen = [], set()
    for query in queries:
        key = query_key(query)
        if key and key not in seen:
            seen.add(key); unique.append(query)
    if not unique:
        return []
    jobs = []
    for query in unique:
        print('Searching:', query)
        jobs.append(search_web(query, max_results=max_results, deadline=deadline))
    if timelimit:
        jobs.append(search_web(unique[0], max_results=max_results, timelimit=timelimit, deadline=deadline))
    results = await asyncio.gather(*jobs)
    if timelimit:
        results[0] = merge_recent(results[0], results.pop(), max_results*2)
    fused = fuse_results(list(zip(unique, results)))
    print(f'Unique websites after RRF: {len(fused)}')
    return fused
