"""Rank fusion and conservative URL identity; no external dependencies."""
from urllib.parse import urlsplit, urlunsplit, unquote_plus

TRACKING = {'fbclid', 'gclid', 'msclkid', 'mc_cid', 'mc_eid'}


def url_key(url):
    """Keep meaningful query parameters, path, protocol and hostname intact."""
    p = urlsplit(url)
    if p.scheme.lower() not in ('http', 'https') or not p.hostname or p.username or p.password:
        raise ValueError('Expected an HTTP(S) URL without credentials')
    port = p.port  # validates malformed ports
    netloc = p.netloc.lower()
    if port == (443 if p.scheme.lower() == 'https' else 80):
        netloc = netloc.rsplit(':', 1)[0]
    parts = [part for part in p.query.split('&') if part and
             not (unquote_plus(part.partition('=')[0]).casefold().startswith('utm_') or
                  unquote_plus(part.partition('=')[0]).casefold() in TRACKING)]
    return urlunsplit((p.scheme.lower(), netloc, p.path or '/', '&'.join(parts), ''))


def query_key(query):
    return ' '.join(query.casefold().split())


def fuse_results(ranked_lists, k=60):
    """Input: [(query, result_list)]. One contribution per URL per unique query."""
    if k <= 0:
        raise ValueError('k must be positive')
    merged, queries = {}, set()
    for query, rows in ranked_lists:
        key = query_key(query)
        if not key or key in queries:
            continue
        queries.add(key)
        seen = set()
        for rank, row in enumerate(rows, 1):
            try:
                identity = url_key(row['url'])
            except (KeyError, TypeError, ValueError):
                continue
            if identity in seen:
                continue
            seen.add(identity)
            candidate = merged.setdefault(identity, {**row, 'url_key': identity,
                'search_query': query, 'query_ranks': {}, 'rrf_score': 0.0})
            candidate['query_ranks'][query] = rank
            candidate['rrf_score'] += 1 / (k + rank)
            if len(row.get('snippet') or '') > len(candidate.get('snippet') or ''):
                candidate['snippet'] = row['snippet']
    return sorted(merged.values(), key=lambda r: (-r['rrf_score'], min(r['query_ranks'].values()), r['url_key']))


def select_with_coverage(ranked, focus_queries, top_k=5):
    """Choose from relevance-approved candidates. Query membership is a proxy, not proof of coverage."""
    if top_k <= 0 or not ranked:
        return []
    remaining = list(ranked)
    chosen = [remaining.pop(0)]  # retain strongest semantic ranking
    uncovered = {query_key(q) for q in focus_queries if q.strip()}
    def matches(row):
        return {query_key(q) for q in row.get('query_ranks', {})}
    uncovered -= matches(chosen[0])
    while remaining and len(chosen) < top_k and uncovered:
        def priority(row):
            covered = matches(row) & uncovered
            best = min((r for q, r in row.get('query_ranks', {}).items()
                        if query_key(q) in covered), default=10**9)
            return (len(covered), -best, row.get('score', 0), row.get('rrf_score', 0))
        best = max(remaining, key=priority)
        if not (matches(best) & uncovered):
            break
        remaining.remove(best)
        chosen.append(best)
        uncovered -= matches(best)
    chosen.extend(remaining[:max(0, top_k-len(chosen))])
    return chosen
