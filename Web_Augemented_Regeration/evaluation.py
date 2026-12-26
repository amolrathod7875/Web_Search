"""V8 offline-reviewable web-search benchmark. Run from the project directory."""
import argparse
import asyncio
import csv
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'benchmark_questions.json'
SCORE_FIELDS = ['intent', 'correctness', 'completeness', 'freshness']
COUNT_PAIRS = [('supported_claims', 'factual_claims'), ('correct_citations', 'citation_instances'),
               ('cited_claims', 'factual_claims'), ('relevant_sources', 'reviewed_sources')]
REVIEW_FIELDS = ['id', 'category', 'question', 'expected_route', 'criteria', 'reference_hints',
                 'retrieved_at', 'answer', 'status', 'actual_route', 'resolved_query',
                 'cited_urls', *SCORE_FIELDS, 'factual_claims', 'supported_claims', 'cited_claims',
                 'citation_instances', 'correct_citations', 'reviewed_sources', 'relevant_sources', 'notes']


def now():
    return datetime.now(timezone.utc).isoformat()


def load_dataset(path=DATASET):
    raw = Path(path).read_bytes()
    cases = json.loads(raw)
    ids = [c['id'] for c in cases]
    if len(ids) != len(set(ids)) or not cases:
        raise ValueError('Dataset IDs must be unique and nonempty')
    return cases, hashlib.sha256(raw).hexdigest()


def read_run(path):
    with Path(path).open(encoding='utf-8') as f:
        entries = [json.loads(line) for line in f if line.strip()]
    if not entries or entries[0].get('type') != 'manifest':
        raise ValueError('Missing run manifest')
    rows = entries[1:]
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate benchmark results')
    return entries[0], rows


def append_json(path, record):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
        f.flush()


def citation_integrity(answer, evidence):
    # Structural check only, not semantic support. Counts unique IDs.
    ids = set(map(int, re.findall(r'\[(\d+)\]', answer or '')))
    source_map = {s['id']: s for s in evidence}
    invalid = sorted(ids - source_map.keys())
    bad_format = bool(re.search(r'【[^】]*\d[^】]*】', answer or '') or
                      any(not re.fullmatch(r'\[\d+\]', m) for m in re.findall(r'\[\s*\d[^\]\n]*\]', answer or '')))
    return {'cited_ids': sorted(ids), 'invalid_ids': invalid, 'bad_format': bad_format,
            'valid': bool(ids) and not invalid and not bad_format,
            'cited_urls': [source_map[i]['url'] for i in sorted(ids) if i in source_map]}


async def evaluate_case(case, rounds, timeout, agent=None, router=None, *, engine="legacy"):
    if engine not in ("legacy","adaptive"): raise ValueError("Unknown engine")
    start = time.perf_counter()
    row = {**case, 'retrieved_at': now(), 'status': 'ERROR', 'answer': '', 'actual_route': None,
           'resolved_query': case['question'], 'verified': False, 'evidence': [], 'issues': [],
           'rounds': 0, 'queries': [], 'timings': {}, 'websites_found': 0, 'websites_crawled': 0}

    async def execute():
        if engine=='adaptive':
            # Benchmark the actual web-first planner, not the old router + agent.
            row['actual_route']='web'
            result=await agent(case['question'],max_rounds=rounds,
                               mode={1:'quick',2:'smart',3:'deep'}[rounds],
                               history=case['history'] if case['use_router'] else ())
            if result['verdict']=='CLARIFY': row['actual_route']='clarify'
            plan=result.get('research_plan') or {}
            row['resolved_query']=plan.get('query',case['question'])
        elif case['use_router']:
            decision = await router(case['question'], case['history'], None)
            row['actual_route'] = decision['route']
            if decision['route'] == 'clarify':
                row.update(status='CLARIFY', answer=decision['clarification'])
                return
            if decision['route'] != 'web':
                row.update(status='ROUTE_ERROR', issues=['Expected a research or clarification route.'])
                return
            row['resolved_query'] = decision['query']
        else:
            row['actual_route'] = 'web'  # forced benchmark route, not evaluated routing accuracy
        if engine=='legacy':
            result = await agent(row['resolved_query'], max_rounds=rounds)
        for key in ('answer','verified','evidence','issues','rounds','queries','timings','websites_found','websites_crawled'):
            if key in result:
                row[key] = result[key]
        row['status'] = result['verdict']
        row['claim_audit'] = result.get('claim_audit')
        for key in ('research_objectives', 'coverage', 'coverage_history', 'logical_llm_calls', 'attempt_history', 'recovery_error'):
            row[key] = result.get(key)

    try:
        await asyncio.wait_for(execute(), timeout=timeout)
    except asyncio.TimeoutError:
        row.update(status='TIMEOUT', issues=['Evaluation deadline exceeded.'])
    except Exception as exc:
        row.update(status='ERROR', issues=[f'{type(exc).__name__}: {exc}'])
    row['elapsed_seconds'] = round(time.perf_counter() - start, 4)
    row['citation_integrity'] = citation_integrity(row['answer'], row['evidence'])
    return row


async def run(args):
    cases, digest = load_dataset(args.dataset)
    if args.category:
        cases = [c for c in cases if c['category'] == args.category]
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError('No selected questions')
    if args.engine=='adaptive':
        from adaptive import run_agent
        route_message=None
    else:
        from agent import run_agent
        from router import route_message
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = dict(type='manifest', version=args.version, dataset_sha256=digest, rounds=args.rounds,
                  timeout=args.timeout, engine=args.engine, selected_ids=[c['id'] for c in cases])
    if output.exists():
        manifest, previous = read_run(output)
        if any(manifest.get(k) != v for k,v in config.items()):
            raise ValueError('Existing run has different settings; use a new output file')
        done = {r['id'] for r in previous}
    else:
        # Exclusive creation avoids accidental overwrite of an existing run.
        with output.open('x', encoding='utf-8') as f:
            f.write(json.dumps({**config, 'started_at': now()})+'\n')
        done = set()
    for i, case in enumerate(cases, 1):
        if case['id'] in done:
            continue
        print(f"\n[{i}/{len(cases)}] {case['id']}: {case['question']}", flush=True)
        row = await evaluate_case(case, args.rounds, args.timeout, run_agent, route_message, engine=args.engine)
        append_json(output, row)
        print(f"{row['status']} | {row['elapsed_seconds']:.2f}s | saved", flush=True)
        if args.pause:
            await asyncio.sleep(args.pause)
    print(f'Results: {output}')


def make_review(run_path, out):
    _, rows = read_run(run_path)
    with Path(out).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for r in rows:
            data = {k:r.get(k,'') for k in REVIEW_FIELDS}
            data.update({k: '' for k in SCORE_FIELDS + [x for pair in COUNT_PAIRS for x in pair]})
            data.update(criteria=' | '.join(r['criteria']), reference_hints=' | '.join(r['reference_hints']),
                        cited_urls=' | '.join(r['citation_integrity']['cited_urls']))
            writer.writerow(data)


def read_scores(path, rows):
    by_id = {r['id']:r for r in rows}
    scores = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for raw in csv.DictReader(f):
            ident = raw['id']
            if ident not in by_id or ident in scores:
                raise ValueError(f'Unknown or duplicate review ID: {ident}')
            parsed = {}
            for k in set(SCORE_FIELDS + [x for pair in COUNT_PAIRS for x in pair]):
                v = (raw.get(k) or '').strip()
                if not v:
                    continue
                n = int(v)
                if n < 0 or (k in SCORE_FIELDS and n > 2):
                    raise ValueError(f'Invalid {k} for {ident}')
                if k == 'freshness' and not by_id[ident]['freshness']:
                    raise ValueError(f'Freshness score not applicable: {ident}')
                parsed[k] = n
            for numerator, denominator in COUNT_PAIRS:
                if numerator in parsed and (denominator not in parsed or parsed[numerator] > parsed[denominator]):
                    raise ValueError(f'Invalid counts for {ident}: {numerator}/{denominator}')
            scores[ident] = parsed
    return scores


def ratio(n,d):
    return {'numerator': n, 'denominator': d, 'percent': round(100*n/d,2) if d else None}


def summarize(rows, scores=None):
    scores = scores or {}
    web = [r for r in rows if r['expected_route']=='web']
    routed = [r for r in rows if r['use_router']]
    answered = [r for r in web if r['verified'] and r['status'] in ('PASS','PARTIAL')]
    latencies = sorted(r['elapsed_seconds'] for r in rows)
    status = Counter(r['status'] for r in rows)
    human = {}
    for key in SCORE_FIELDS:
        eligible = [r for r in rows if key!='freshness' or r['freshness']]
        vals = [scores[r['id']][key] for r in eligible if key in scores.get(r['id'],{})]
        human[key] = {**ratio(sum(vals),2*len(vals)), 'reviewed':len(vals), 'eligible':len(eligible)}
    for num, den in COUNT_PAIRS:
        vals = [s for s in scores.values() if num in s and den in s]
        human[f'{num}_per_{den}'] = {**ratio(sum(s[num] for s in vals),sum(s[den] for s in vals)), 'reviewed':len(vals)}
    claims = human['supported_claims_per_factual_claims']
    human['unsupported_claim_rate'] = ratio(claims['denominator']-claims['numerator'],claims['denominator'])
    return {'cases':len(rows), 'status_counts':dict(status),
            'web_answer_rate':ratio(len(answered),len(web)),
            'model_pass_rate':ratio(sum(r['status']=='PASS' for r in web),len(web)),
            'routing_accuracy_on_router_cases':ratio(sum(r['actual_route']==r['expected_route'] for r in routed),len(routed)),
            'citation_id_integrity':ratio(sum(r['citation_integrity']['valid'] for r in answered),len(answered)),
            'latency_seconds':{'median':statistics.median(latencies) if latencies else None,
                               'p95':latencies[math.ceil(.95*len(latencies))-1] if latencies else None},
            'human_review':human}


def report(args):
    manifest, rows = read_run(args.run)
    scores = read_scores(args.review, rows) if args.review else {}
    result = {'manifest':manifest, 'completed':len(rows), 'planned':len(manifest['selected_ids']),
              'overall':summarize(rows,scores),
              'by_category':{cat:summarize([r for r in rows if r['category']==cat],
                                            {r['id']:scores[r['id']] for r in rows if r['category']==cat and r['id'] in scores})
                             for cat in sorted({r['category'] for r in rows})}}
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if args.output:
        with Path(args.output).open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2,ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    r = sub.add_parser('run'); r.add_argument('--dataset',default=str(DATASET)); r.add_argument('--output',required=True)
    r.add_argument('--version',required=True); r.add_argument('--rounds',type=int,choices=[1,2,3],default=2)
    r.add_argument('--timeout',type=float,default=180); r.add_argument('--pause',type=float,default=2)
    r.add_argument('--limit',type=int); r.add_argument('--category'); r.add_argument('--engine',choices=['legacy','adaptive'],default='legacy')
    v = sub.add_parser('review'); v.add_argument('--run',required=True); v.add_argument('--output',required=True)
    s = sub.add_parser('report'); s.add_argument('--run',required=True); s.add_argument('--review'); s.add_argument('--output')
    a = p.parse_args()
    if a.command=='run':
        if a.timeout<=0 or a.pause<0 or (a.limit is not None and a.limit<=0): p.error('Invalid limits')
        asyncio.run(run(a))
    elif a.command=='review': make_review(a.run,a.output)
    else: report(a)

if __name__=='__main__': main()
