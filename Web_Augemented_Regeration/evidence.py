"""Bounded, multi-query lexical + semantic passage selection."""
import math
import os
import re
from collections import Counter, defaultdict
from reranker import score_pairs, validate_scores

STOP_WORDS = set('''a an the is are was were be been being of in on at to for from by with and or as it its this that these those what which who how why when where can could should would do does did me my you your explain tell please bro about'''.split())


def tokenize(text):
    return [w for w in re.findall(r'\b[^\W_]+\b', text.casefold()) if w not in STOP_WORDS]


def split_passages(text, max_words=160, overlap=30):
    if not 0 <= overlap < max_words:
        raise ValueError('Invalid passage size or overlap')
    words = list(re.finditer(r'\S+', text))
    passages = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        # Prefer nearby paragraph boundaries without losing contiguous context.
        if end < len(words):
            for i in range(end - 1, max(start + max_words // 2, start + overlap), -1):
                if '\n\n' in text[words[i-1].end():words[i].start()]:
                    end = i
                    break
        passages.append(text[words[start].start():words[end-1].end()])
        if end == len(words):
            break
        start = end - overlap
    return passages


def distinct_queries(query, optimized_query, research_queries):
    items = [query, *(research_queries or [optimized_query])]
    result, seen = [], set()
    for item in items:
        if not isinstance(item, str):
            continue
        item = ' '.join(item.split())
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            result.append(item)
    # V9 permits up to nine logical searches, plus original if distinct.
    return result[:10]


def bm25_matrix(candidates, queries):
    counts = [Counter(p['tokens']) for p in candidates]
    n = len(counts)
    avgdl = sum(sum(c.values()) for c in counts) / n
    df = Counter()
    for c in counts:
        df.update(c.keys())
    result = []
    for q in queries:
        terms = set(tokenize(q))
        row = []
        for c in counts:
            length = sum(c.values())
            score = 0.0
            for term in terms:
                if c[term]:
                    idf = math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
                    score += idf * c[term] * 2.5 / (c[term] + 1.5 * (0.25 + 0.75 * length / avgdl))
            row.append(score)
        result.append(row)
    return result


def shortlist(candidates, lexical, limit=48):
    best = [max(row[i] for row in lexical) for i in range(len(candidates))]
    orders = [sorted(range(len(candidates)), key=lambda i: (-row[i], i)) for row in lexical]
    selected = dict()
    def add(i):
        if len(selected) < limit:
            selected.setdefault(i, None)
    # Each query gets a chance, then each source, including zero-overlap pages.
    for rank in range(2):
        for row, order in zip(lexical, orders):
            if rank < len(order) and row[order[rank]] > 0:
                add(order[rank])
    by_source = defaultdict(list)
    for i, p in enumerate(candidates):
        by_source[p['source']['id']].append(i)
    for indices in by_source.values():
        add(max(indices, key=lambda i: best[i]))
    # Sample another section of each page if the first has no lexical signal.
    for indices in by_source.values():
        if len(indices) > 1 and max(best[i] for i in indices) == 0:
            add(indices[len(indices)//2])
    for i in sorted(range(len(candidates)), key=lambda i: (-best[i], i)):
        if best[i] > 0:
            add(i)
    # Remaining room is distributed across pages rather than first-page bias.
    for rank in range(max(map(len, by_source.values()), default=0)):
        if len(selected) >= limit:
            break
        for indices in by_source.values():
            if rank < len(indices):
                add(indices[rank])
    return list(selected)


def rank_positions(values, eligible):
    return {i: rank for rank, i in enumerate(sorted(eligible, key=lambda i: (-values[i], i)), 1)}


def duplicate(a, b):
    # Exact normalized duplicates only: near-duplicates can disagree on
    # prices, dates, negation or other facts and must remain distinguishable.
    return ' '.join(a['text'].casefold().split()) == ' '.join(b['text'].casefold().split())


def select_evidence(query, optimized_query, sources, top_k=15, max_per_source=3,
                    research_queries=None, candidate_limit=48, scorer=None):
    if min(top_k, max_per_source, candidate_limit) < 1:
        return []
    queries = distinct_queries(query, optimized_query, research_queries)
    candidates = []
    for source in sources:
        for index, text in enumerate(split_passages(source['content'])):
            tokens = tokenize(text)
            if tokens:
                candidates.append({'source':source, 'index':index, 'text':text,
                                   'tokens':tokens})
    if not candidates or not queries:
        return []
    lexical = bm25_matrix(candidates, queries)
    pool = shortlist(candidates, lexical, min(candidate_limit, 48))
    # Always retain the lexical ranking for a reproducible fallback.
    backend = 'bm25'
    semantic = None
    if scorer is not None or os.getenv('WEB_RERANKER', 'bge').lower() != 'off':
        pairs = [(q, candidates[i]['source']['title'] + '\n' + candidates[i]['text'])
                 for q in queries for i in pool]
        try:
            scores = validate_scores((scorer or score_pairs)(pairs), len(pairs))
            semantic = [dict(zip(pool, scores[j*len(pool):(j+1)*len(pool)]))
                        for j in range(len(queries))]
            backend = 'bge' if scorer is None else 'custom'
        except Exception as exc:
            print('Semantic reranker unavailable; BM25 fallback:', type(exc).__name__, str(exc)[:180])
    # Semantic score + lexical rank bonus per objective. Strong semantic-only
    # matches can outrank keyword matches. Max across objectives prevents
    # many similar queries from swamping a specialized requirement.
    per_query = []
    for j, row in enumerate(lexical):
        eligible = [i for i in pool if row[i] > 0 or (semantic is not None and semantic[j][i] >= .5)]
        lr = rank_positions(row, [i for i in eligible if row[i] > 0])
        fused = {i: ((1 if semantic is None else .2)*61/(60+lr[i]) if i in lr else 0)
                  + (.8*semantic[j][i] if semantic is not None else 0) for i in eligible}
        per_query.append(fused)
    global_scores = {i:max((r.get(i,0) for r in per_query), default=0) for i in pool}
    chosen, counts = [], Counter()
    def accept(i):
        if i in chosen or len(chosen) >= top_k or global_scores[i] <= 0:
            return False
        sid = candidates[i]['source']['id']
        if counts[sid] >= max_per_source or any(duplicate(candidates[i], candidates[x]) for x in chosen):
            return False
        chosen.append(i)
        counts[sid] += 1
        return True
    # Reserve a strong candidate for each query if not already covered near its top.
    for scores in per_query:
        ordered = sorted(scores, key=lambda i: (-scores[i], i))
        if any(i in chosen for i in ordered[:3]):
            continue
        for i in ordered:
            if accept(i):
                break
    # Fill remaining slots by relevance, preferring a new source on ties.
    while len(chosen) < top_k:
        remaining = sorted(pool, key=lambda i: (-global_scores[i], counts[candidates[i]['source']['id']], i))
        if not any(accept(i) for i in remaining):
            break
    grouped = defaultdict(list)
    for i in chosen:
        grouped[candidates[i]['source']['id']].append(i)
    evidence = []
    for indices in grouped.values():
        indices.sort(key=lambda i: candidates[i]['index'])
        source = candidates[indices[0]]['source']
        evidence.append({**source, 'content':'\n\n---\n\n'.join(candidates[i]['text'] for i in indices),
                         'passage_count':len(indices), 'evidence_backend':backend,
                         'passages':[{'id':f"{source['id']}:{candidates[i]['index']+1}",
                                      'text':candidates[i]['text'],
                                      'rank_score':global_scores[i],
                                      'semantic_score':max(r[i] for r in semantic) if semantic is not None else None}
                                     for i in indices]})
    print(f'Evidence: {len(candidates)} passages | shortlist {len(pool)} | selected {len(chosen)} | {backend}')
    return evidence
