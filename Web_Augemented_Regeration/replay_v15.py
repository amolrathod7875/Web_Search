"""Controlled passage-selection experiments for V13/V14. Local research only."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def seal(payload):
    return {'payload': payload, 'sha256': digest(payload)}


def unseal(record):
    if not isinstance(record, dict) or digest(record['payload']) != record['sha256']:
        raise ValueError('Integrity check failed: snapshot or experiment has changed')
    return record['payload']


def queries_for(question, extra):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question is required')
    out, seen = [], set()
    for q in [question, *extra]:
        q = ' '.join(q.split())
        if q and q.casefold() not in seen:
            out.append(q)
            seen.add(q.casefold())
    if len(out) > 10:
        raise ValueError('At most ten distinct queries')
    return out


def make_snapshot(question, queries, sources, *, capture_info=None):
    if not sources:
        raise ValueError('No usable sources captured')
    ids = set()
    for source in sources:
        sid = source.get('id')
        if type(sid) is not int or sid < 1 or sid in ids:
            raise ValueError('Invalid or duplicate source ID')
        ids.add(sid)
        for field in ('title', 'url', 'content'):
            if not isinstance(source.get(field), str) or not source[field].strip():
                raise ValueError(f'Invalid source field: {field}')
        parsed = urlsplit(source['url'])
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise ValueError('Invalid source URL')
    if len(sources) > 15:
        raise ValueError('Maximum 15 sources per snapshot')
    return seal({'schema': 'v15-snapshot-1', 'question': question,
                 'queries': queries_for(question, queries), 'sources': sources,
                 'captured_at': datetime.now(timezone.utc).isoformat(),
                 'capture_info': capture_info or {}})


async def capture(args):
    # Explicit queries and RRF order only: this is a retrieval experiment,
    # not the complete agent's search/ranking/verification loop.
    from search import multi_query_search
    from crawl import crawl_web
    from freshness import temporal_window
    queries = queries_for(args.question, args.search_query)
    if not 1 <= args.pages <= 15:
        raise ValueError('pages must be between 1 and 15')
    window = temporal_window(args.question)
    results = await multi_query_search(queries, max_results=5,
                                       **({'timelimit': window} if window else {}))
    chosen = results[:args.pages]
    if not chosen:
        raise ValueError('No search results')
    sources = await crawl_web(' '.join(queries), chosen)
    # Preserve only usable sources; source IDs stay unchanged in replay.
    record = make_snapshot(args.question, queries, sources,
                           capture_info={'search_method': 'DDGS/RRF, explicit queries',
                                         'temporal_window': window,
                                         'requested_pages': args.pages,
                                         'candidate_urls': [x['url'] for x in chosen]})
    save_json(args.output, record)
    print(f'Captured {len(sources)} usable sources: {args.output}')


def selected_passages(evidence, snapshot):
    from evidence import split_passages
    source_map = {s['id']: s for s in snapshot['sources']}
    pool = {}
    backends = set()
    for source in evidence:
        sid = source['id']
        if sid not in source_map:
            raise ValueError('Unknown selected source')
        original = source_map[sid]
        original_passages = split_passages(original['content'])
        backends.add(source.get('evidence_backend'))
        for p in source['passages']:
            pid = p['id']
            prefix, sep, idx = pid.partition(':')
            if (prefix != str(sid) or sep != ':' or not idx.isascii() or not idx.isdigit()
                    or not 1 <= int(idx) <= len(original_passages)
                    or p['text'] != original_passages[int(idx)-1] or pid in pool):
                raise ValueError('Invalid or altered selected passage')
            pool[pid] = {'passage_id': pid, 'source_id': sid, 'title': original['title'],
                         'url': original['url'], 'text': p['text']}
    return pool, backends


def fingerprint():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ('evidence.py', 'reranker.py') if (root/name).is_file()}


def compare(snapshot_record, *, top_k=15, max_per_source=3, candidate_limit=48, selector=None):
    snapshot = unseal(snapshot_record)
    if snapshot.get('schema') != 'v15-snapshot-1':
        raise ValueError('Unsupported snapshot schema')
    if not (1 <= top_k <= 48 and 1 <= max_per_source <= top_k and 1 <= candidate_limit <= 48):
        raise ValueError('Invalid evidence budget')
    if selector is None:
        from evidence import select_evidence as selector
    # Both runs use exactly the same frozen inputs and evidence settings.
    # The only intended ranking variable is WEB_RERANKER.
    settings = {'top_k': top_k, 'max_per_source': max_per_source,
                'candidate_limit': candidate_limit}
    runs, union = {}, {}
    for name, mode in [('bm25', 'off'), ('hybrid', 'bge')]:
        start = time.perf_counter()
        with patch.dict(os.environ, {'WEB_RERANKER': mode}):
            evidence = selector(query=snapshot['question'], optimized_query=snapshot['question'],
                                sources=json.loads(json.dumps(snapshot['sources'])),
                                research_queries=snapshot['queries'], **settings)
        elapsed = time.perf_counter() - start
        passages, backends = selected_passages(evidence, snapshot)
        expected = 'bm25' if name == 'bm25' else 'bge'
        if backends and backends != {expected}:
            raise RuntimeError(f'{name}: expected {expected}, got {backends}; comparison aborted')
        if name == 'hybrid' and not passages:
            # V12 selector does not expose backend when nothing was selected.
            raise RuntimeError('Hybrid run selected no passages; backend cannot be confirmed')
        for pid, row in passages.items():
            if pid in union and union[pid] != row:
                raise ValueError('Passage text changed between runs')
            union[pid] = row
        runs[name] = {'backend': expected, 'selected_ids': sorted(passages),
                      'elapsed_seconds': elapsed}
    return seal({'schema': 'v15-comparison-1', 'snapshot_sha256': snapshot_record['sha256'],
                 'question': snapshot['question'], 'queries': snapshot['queries'],
                 'settings': settings, 'fingerprint': fingerprint(),
                 'reranker_model': os.getenv('WEB_RERANKER_MODEL', 'BAAI/bge-reranker-v2-m3'),
                 'reranker_device': os.getenv('WEB_RERANKER_DEVICE', 'cpu'),
                 'runs': runs, 'pool': [union[k] for k in sorted(union)]})


FIELDS = ['experiment_sha256', 'passage_id', 'question', 'title', 'url', 'text', 'grade', 'notes']


def safe_cell(value):
    # Reduce spreadsheet formula injection risk from untrusted page text.
    # Reviewers must preserve this escaped representation when editing CSV.
    return "'" + value if value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n')) else value


def review_rows(record):
    data = unseal(record)
    if data.get('schema') != 'v15-comparison-1':
        raise ValueError('Unsupported experiment schema')
    rows = [dict(experiment_sha256=record['sha256'], passage_id=p['passage_id'],
                 question=safe_cell(data['question']), title=safe_cell(p['title']), url=safe_cell(p['url']),
                 text=safe_cell(p['text']), grade='', notes='') for p in data['pool']]
    # Blind method membership, not publisher identity. Deterministic order.
    random.Random(record['sha256']).shuffle(rows)
    return rows


def write_review(record, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(review_rows(record))


def read_grades(record, path):
    expected = {r['passage_id']: r for r in review_rows(record)}
    grades = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            pid = row.get('passage_id')
            if pid not in expected or pid in grades:
                raise ValueError('Unknown or duplicate reviewed passage')
            original = expected[pid]
            if any(row.get(k) != original[k] for k in FIELDS if k not in ('grade', 'notes')):
                raise ValueError('Review does not match frozen experiment or evidence text')
            if row.get('grade', '').strip() not in ('0', '1', '2'):
                raise ValueError(f'Unreviewed or invalid grade for {pid}')
            grades[pid] = int(row['grade'].strip())
    if set(grades) != set(expected):
        raise ValueError('Incomplete review: all pooled passages must be judged')
    return grades


def metrics(record, grades):
    data = unseal(record)
    pool = {p['passage_id']: p for p in data['pool']}
    if set(grades) != set(pool) or any(type(g) is not int or g not in (0,1,2) for g in grades.values()):
        raise ValueError('Complete 0/1/2 passage grades required')
    relevant = {pid for pid, grade in grades.items() if grade >= 1}
    high = {pid for pid, grade in grades.items() if grade == 2}
    result, sets = {}, {}
    for name in ('bm25', 'hybrid'):
        run = data['runs'][name]
        ids = set(run['selected_ids'])
        if not ids <= pool.keys() or len(ids) != len(run['selected_ids']):
            raise ValueError('Invalid selected passage IDs')
        sets[name] = ids
        n = len(ids)
        result[name] = {'selected': n, 'relevant': len(ids & relevant), 'highly_relevant': len(ids & high),
                        'precision_selected': len(ids & relevant)/n if n else None,
                        'high_relevance_fraction': len(ids & high)/n if n else None,
                        'mean_grade': sum(grades[p] for p in ids)/n if n else None,
                        'pooled_recall': len(ids & relevant)/len(relevant) if relevant else None,
                        'unique_sources': len({pool[p]['source_id'] for p in ids}),
                        'elapsed_seconds': run['elapsed_seconds']}
    a,b = sets['bm25'],sets['hybrid']
    deltas = {}
    for k in ('precision_selected','high_relevance_fraction','mean_grade','pooled_recall'):
        x,y = result['bm25'][k],result['hybrid'][k]
        deltas[k] = y-x if x is not None and y is not None else None
    return {'experiment_sha256': record['sha256'], 'question': data['question'],
            'pool_size': len(pool), 'relevant_in_pool': len(relevant), 'methods': result,
            'hybrid_minus_bm25': deltas, 'overlap_jaccard': len(a&b)/len(a|b) if a|b else None,
            'relevant_only_bm25': sorted((a-b)&relevant), 'relevant_only_hybrid': sorted((b-a)&relevant),
            'limitations': ['Pooled recall is relative only to the union of selected passages, not all relevant web evidence.',
                            'Passage relevance is not factual answer correctness.',
                            'One snapshot is descriptive, not a statistically generalizable result.',
                            'Hybrid elapsed time may include cold model loading.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('capture'); c.add_argument('--question', required=True)
    c.add_argument('--search-query', action='append', default=[]); c.add_argument('--pages', type=int, default=10)
    c.add_argument('--output', required=True)
    x = sub.add_parser('compare'); x.add_argument('--snapshot', required=True); x.add_argument('--output', required=True)
    x.add_argument('--top-k', type=int, default=15); x.add_argument('--max-per-source', type=int, default=3)
    x.add_argument('--candidate-limit', type=int, default=48)
    r = sub.add_parser('review'); r.add_argument('--experiment', required=True); r.add_argument('--output', required=True)
    p = sub.add_parser('report'); p.add_argument('--experiment', required=True); p.add_argument('--review', required=True); p.add_argument('--output')
    args = parser.parse_args()
    if args.command == 'capture': asyncio.run(capture(args))
    elif args.command == 'compare':
        result = compare(read_json(args.snapshot), top_k=args.top_k, max_per_source=args.max_per_source,
                         candidate_limit=args.candidate_limit)
        save_json(args.output, result)
        print(f'Compared identical snapshot; review {len(result["payload"]["pool"])} passages.')
    elif args.command == 'review': write_review(read_json(args.experiment), args.output)
    else:
        record = read_json(args.experiment)
        result = metrics(record, read_grades(record, args.review))
        if args.output: save_json(args.output, result)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
