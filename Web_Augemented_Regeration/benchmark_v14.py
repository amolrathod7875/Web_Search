"""Paired, independently reviewed benchmarks. No model is used to score answers."""
import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import evaluation as ev

ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT / 'benchmark_holdout.json'


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def choose_cases(args):
    cases, digest = ev.load_dataset(args.dataset)
    if args.category:
        cases = [c for c in cases if c['category'] == args.category]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError('limit must be positive')
        cases = cases[:args.limit]
    if not cases:
        raise ValueError('No selected cases')
    return cases, digest


def fingerprint(root=ROOT):
    # Allowlist configuration only; never record API keys, .env contents, or full environment.
    defaults = {'GROQ_MODEL':'openai/gpt-oss-120b', 'WEB_VERIFIER_MODEL':'',
                'WEB_RERANKER':'bge', 'WEB_RERANKER_DEVICE':'cpu',
                'WEB_RERANKER_MODEL':'BAAI/bge-reranker-v2-m3', 'DDGS_BACKEND':'auto',
                'DDGS_FALLBACK_BACKENDS':'', 'DDGS_REGION':'', 'DDGS_TIMEOUT':'', 'DDGS_MAX_BACKENDS':'',
                'WEB_V16_RERANK':'adaptive', 'WEB_V16_EVIDENCE_TOKENS':'2000',
                'WEB_EVIDENCE_TOKEN_BUDGET':'2200', 'WEB_REQUEST_TOKEN_BUDGET':'7000',
                'WEB_MAX_COMPLETION_TOKENS':'2400', 'WEB_RATE_LIMIT_RETRIES':'2'}
    settings = {k:os.getenv(k,v) for k,v in defaults.items()}
    packages = {}
    for pkg in ('ddgs','crawl4ai','groq','python-dotenv','FlagEmbedding','torch','transformers','tiktoken'):
        try: packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError: packages[pkg] = None
    paths = sorted(p for p in Path(root).glob('*.py') if not p.name.startswith('test_'))
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {'python':platform.python_version(), 'settings':settings, 'packages':packages,
            'source_hashes':hashes}


async def run(args):
    cases,digest = choose_cases(args)
    if args.timeout <= 0 or args.pause < 0:
        raise ValueError('Invalid timeout or pause')
    # Import first so the application's load_dotenv() has already executed.
    if args.engine=='adaptive':
        from adaptive import run_agent
        route_message=None
    else:
        from agent import run_agent
        from router import route_message
    manifest = dict(type='manifest', kind='engine', version=args.version,
                    dataset_sha256=digest, selected_ids=[c['id'] for c in cases],
                    rounds=args.rounds, timeout=args.timeout, pause=args.pause,
                    experiment=args.experiment, engine=args.engine, fingerprint=fingerprint())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        old, rows = ev.read_run(output)
        if any(old.get(k) != v for k,v in manifest.items()):
            raise ValueError('Run configuration or code changed. Use a new output file.')
        done = {r['id'] for r in rows}
        if not done <= set(manifest['selected_ids']):
            raise ValueError('Unexpected result IDs in existing run')
    else:
        with output.open('x',encoding='utf-8') as f:
            f.write(json.dumps({**manifest,'started_at':ev.now()})+'\n')
        done = set()
    for case in cases:
        if case['id'] in done: continue
        print(f"\n{case['id']}: {case['question']}",flush=True)
        row = await ev.evaluate_case(case,args.rounds,args.timeout,run_agent,route_message,engine=args.engine)
        ev.append_json(output,row)
        print(f"{row['status']} | {row['elapsed_seconds']}s | saved",flush=True)
        if args.pause: await asyncio.sleep(args.pause)


def external_template(args):
    cases,digest = choose_cases(args)
    write_json(args.output, {'dataset_sha256':digest,'system':args.system,
        'cases':[{'id':c['id'],'question':c['question'],'history':c['history'],
                  'answer':'','captured_at':'','sources':[]} for c in cases]})


def import_external(args):
    cases,digest=ev.load_dataset(args.dataset)
    byid={c['id']:c for c in cases}
    raw=json.loads(Path(args.input).read_text(encoding='utf-8'))
    if raw['dataset_sha256'] != digest: raise ValueError('Dataset hash mismatch')
    if not isinstance(raw.get('system'),str) or not raw['system'].strip(): raise ValueError('System label required')
    rows=[]; seen=set()
    for item in raw['cases']:
        ident=item['id']
        if ident in seen or ident not in byid: raise ValueError('Unknown or duplicate case')
        seen.add(ident); case=byid[ident]
        if item['question']!=case['question'] or item['history']!=case['history']:
            raise ValueError(f'Question or history altered: {ident}')
        if not isinstance(item['answer'],str) or not item['answer'].strip():
            raise ValueError(f'Missing external answer: {ident}')
        stamp=datetime.fromisoformat(item['captured_at'].replace('Z','+00:00'))
        if stamp.tzinfo is None: raise ValueError('Capture date must include timezone')
        urls=item['sources']
        if not isinstance(urls,list) or not all(isinstance(u,str) and u.startswith(('https://','http://')) for u in urls):
            raise ValueError('Sources must be a list of captured HTTP(S) URLs')
        rows.append({**case,'retrieved_at':stamp.isoformat(),'answer':item['answer'],
            'status':'EXTERNAL','actual_route':None,'resolved_query':case['question'],
            'verified':False,'elapsed_seconds':None,'evidence':[],
            'citation_integrity':{'valid':None,'cited_urls':urls},'issues':[]})
    if not rows: raise ValueError('No external answers')
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for record in [{'type':'manifest','kind':'external','version':raw['system'],
                       'dataset_sha256':digest,'selected_ids':[r['id'] for r in rows],
                       'started_at':ev.now()},*rows]:
            f.write(json.dumps(record,ensure_ascii=False)+'\n')


def validate_run(manifest,rows):
    planned=manifest['selected_ids']
    if len(planned)!=len(set(planned)) or not planned: raise ValueError('Invalid planned IDs')
    if not manifest.get('dataset_sha256'): raise ValueError('Missing dataset hash')
    if set(planned)!={r['id'] for r in rows}: raise ValueError('Run incomplete: finish all planned cases first')


def bound_scores(path, rows):
    if not path: return {}
    byid={r['id']:r for r in rows}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            original=byid.get(row['id'])
            if original is None or row.get('question')!=original['question'] or row.get('answer')!=original['answer']:
                raise ValueError('Review question/answer does not match run: '+row['id'])
            # Prevent accidentally grading an answer with another run's source list or rubric.
            if row.get('cited_urls')!=' | '.join(original['citation_integrity']['cited_urls']):
                raise ValueError('Review sources do not match run: '+row['id'])
            if row.get('criteria')!=' | '.join(original['criteria']):
                raise ValueError('Review criteria do not match run: '+row['id'])
            if row.get('retrieved_at')!=original['retrieved_at']:
                raise ValueError('Review capture date does not match run: '+row['id'])
    return ev.read_scores(path,rows)


def paired_score(ids, scores_a, scores_b, field, seed=14):
    pairs=[(scores_a[i][field],scores_b[i][field]) for i in ids
           if field in scores_a.get(i,{}) and field in scores_b.get(i,{})]
    n=len(pairs)
    if not n: return {'paired_reviewed':0,'eligible':len(ids),'a_percent':None,'b_percent':None,'delta_pp':None}
    a=100*sum(x for x,y in pairs)/(2*n); b=100*sum(y for x,y in pairs)/(2*n)
    diffs=[50*(y-x) for x,y in pairs]
    # Descriptive paired bootstrap, not a guarantee of population accuracy.
    interval=None
    if n>=10:
        rng=random.Random(seed)
        boot=sorted(statistics.mean(rng.choices(diffs,k=n)) for _ in range(2000))
        interval=[round(boot[49],2),round(boot[1949],2)]
    return {'paired_reviewed':n,'eligible':len(ids),'a_percent':round(a,2),'b_percent':round(b,2),
            'delta_pp':round(b-a,2),'b_wins':sum(y>x for x,y in pairs),
            'ties':sum(y==x for x,y in pairs),'b_losses':sum(y<x for x,y in pairs),
            'bootstrap_95_pp':interval}


def paired_counts(ids,a,b,num,den):
    matched=[i for i in ids if all(k in a.get(i,{}) and k in b.get(i,{}) for k in (num,den))]
    x=ev.ratio(sum(a[i][num] for i in matched),sum(a[i][den] for i in matched))
    y=ev.ratio(sum(b[i][num] for i in matched),sum(b[i][den] for i in matched))
    delta=None if x['percent'] is None or y['percent'] is None else round(y['percent']-x['percent'],2)
    return {'paired_reviewed':len(matched),'eligible':len(ids),'a':x,'b':y,'delta_pp':delta}


def compare_runs(ma,ra,mb,rb,sa=None,sb=None):
    sa=sa or {}; sb=sb or {}
    validate_run(ma,ra); validate_run(mb,rb)
    if ma['dataset_sha256']!=mb['dataset_sha256'] or set(ma['selected_ids'])!=set(mb['selected_ids']):
        raise ValueError('Comparisons require identical dataset and selected IDs')
    a={r['id']:r for r in ra}; b={r['id']:r for r in rb}; ids=sorted(a)
    for i in ids:
        for k in ('question','category','criteria','history','freshness','expected_route','use_router'):
            if a[i][k]!=b[i][k]: raise ValueError(f'Case mismatch: {i} {k}')
    warnings=['Live search varies over time; this is not a fixed-evidence causal ablation.',
              'Scores are conditional on the reviewed pairs. Review failures too; do not drop them.']
    for key in ('engine','rounds','timeout','pause','fingerprint'):
        if ma.get(key)!=mb.get(key): warnings.append(f'Different {key}; interpret as a configuration/release comparison.')
    if not ma.get('fingerprint') or not mb.get('fingerprint'):
        warnings.append('At least one run lacks a code/configuration fingerprint.')
    def metrics(subset):
        scores={k:paired_score([i for i in subset if k!='freshness' or a[i]['freshness']],sa,sb,k)
                for k in ev.SCORE_FIELDS}
        counts={f'{n}_per_{d}':paired_counts(subset,sa,sb,n,d) for n,d in ev.COUNT_PAIRS}
        # Unsupported fraction is the complement of reviewed supported claims.
        counts['unsupported_claim_rate']=paired_counts(subset,
            {i:{**v,'unsupported_claims':v['factual_claims']-v['supported_claims']} for i,v in sa.items() if 'factual_claims' in v and 'supported_claims' in v},
            {i:{**v,'unsupported_claims':v['factual_claims']-v['supported_claims']} for i,v in sb.items() if 'factual_claims' in v and 'supported_claims' in v},
            'unsupported_claims','factual_claims')
        return {'scores':scores,'counts':counts}
    def operational(m,rows):
        if m.get('kind')=='external': return None
        report=ev.summarize(rows)
        return {k:v for k,v in report.items() if k!='human_review'}
    failures=[]
    for i in ids:
        x,y=sa.get(i,{}),sb.get(i,{})
        regressed=[k for k in ev.SCORE_FIELDS if k in x and k in y and y[k]<x[k]]
        issues=[k for k in ev.SCORE_FIELDS if k in y and y[k]<2]
        if regressed or issues or b[i]['status'] not in ('PASS','CLARIFY','EXTERNAL'):
            failures.append({'id':i,'question':b[i]['question'],'category':b[i]['category'],
                'a_status':a[i]['status'],'b_status':b[i]['status'],'regressed':regressed,
                'b_reviewed_weaknesses':issues,'b_issues':b[i].get('issues',[])})
    overall=metrics(ids)
    if overall['scores']['correctness']['paired_reviewed']<len(ids):
        warnings.append('Factual correctness review is incomplete; do not claim a final accuracy result.')
    return {'a':ma,'b':mb,'paired_cases':len(ids),'warnings':warnings,'overall':overall,
            'operational':{'a':operational(ma,ra),'b':operational(mb,rb)},
            'by_category':{cat:metrics([i for i in ids if a[i]['category']==cat]) for cat in sorted({a[i]['category'] for i in ids})},
            'failure_cases':failures}


def compare(args):
    ma,ra=ev.read_run(args.a); mb,rb=ev.read_run(args.b)
    result=compare_runs(ma,ra,mb,rb,bound_scores(args.review_a,ra),bound_scores(args.review_b,rb))
    if args.output: write_json(args.output,result)
    print(f"{ma['version']} (A) vs {mb['version']} (B): {result['paired_cases']} cases")
    for k,v in result['overall']['scores'].items():
        print(f"{k:15} A={v['a_percent']} B={v['b_percent']} delta={v['delta_pp']} pp; reviewed {v['paired_reviewed']}/{v['eligible']}")
    for w in result['warnings']: print('NOTE:',w)
    print('Failure cases:',len(result['failure_cases']))
    if args.output: print('Saved:',args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run'); r.add_argument('--version',required=True); r.add_argument('--experiment',default='baseline')
    r.add_argument('--rounds',type=int,choices=[1,2,3],default=2); r.add_argument('--timeout',type=float,default=300); r.add_argument('--pause',type=float,default=2); r.add_argument('--engine',choices=['legacy','adaptive'],default='legacy')
    t=sub.add_parser('external-template'); t.add_argument('--system',required=True)
    for s in (r,t):
        s.add_argument('--dataset',default=str(HOLDOUT)); s.add_argument('--limit',type=int); s.add_argument('--category'); s.add_argument('--output',required=True)
    x=sub.add_parser('import-external'); x.add_argument('--dataset',default=str(HOLDOUT)); x.add_argument('--input',required=True); x.add_argument('--output',required=True)
    c=sub.add_parser('compare'); c.add_argument('--a',required=True); c.add_argument('--b',required=True); c.add_argument('--review-a'); c.add_argument('--review-b'); c.add_argument('--output')
    v=sub.add_parser('review'); v.add_argument('--run',required=True); v.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='run': asyncio.run(run(a))
    elif a.command=='external-template': external_template(a)
    elif a.command=='import-external': import_external(a)
    elif a.command=='review':
        Path(a.output).parent.mkdir(parents=True,exist_ok=True); ev.make_review(a.run,a.output)
    else: compare(a)

if __name__=='__main__': main()
