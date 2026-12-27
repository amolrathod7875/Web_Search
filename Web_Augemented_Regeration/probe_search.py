"""Test registered DDGS backends independently; no LLM calls or URL guesses."""
import argparse
import time
from collections import Counter
from importlib.metadata import version, PackageNotFoundError
from urllib.parse import urlsplit
from ddgs import DDGS
from web_urls import result_url
from fusion import url_key
from search import registered_backends, GENERAL_PREFERENCE


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('query', nargs='?')
    p.add_argument('--backends', help='Comma-separated registered text engines; default: registered general search candidates')
    p.add_argument('--timeout', type=int, default=20, help='DDGS network timeout in seconds (not a strict wall-clock deadline)')
    p.add_argument('--max-results', type=int, default=10)
    p.add_argument('--list-backends', action='store_true')
    args=p.parse_args(argv)
    try:
        print('DDGS version:',version('ddgs'))
    except PackageNotFoundError:
        print('DDGS package version unavailable.')
    try:
        available=registered_backends()
    except RuntimeError as exc:
        p.error(str(exc))
    print('Registered text backends:',', '.join(available))
    if args.list_backends:
        return
    if not args.query or not args.query.strip():
        p.error('A query is required unless --list-backends is used.')
    if not 1 <= args.timeout <= 60 or not 1 <= args.max_results <= 30:
        p.error('--timeout must be 1–60 and --max-results must be 1–30.')
    if args.backends is None:
        backends=[b for b in GENERAL_PREFERENCE if b in available]
    else:
        backends=list(dict.fromkeys(x.strip().lower() for x in args.backends.split(',') if x.strip()))
    invalid=[b for b in backends if b not in available or b in ('auto','all')]
    if invalid or not backends:
        p.error('Select registered text backends only. Invalid: '+(', '.join(invalid) or '(none selected)')+'. Available: '+', '.join(available))
    summary=[]
    for backend in backends:
        print('\nBackend requested:',backend,flush=True)
        start=time.perf_counter(); counts=Counter(); seen=set(); error='-'
        try:
            rows=DDGS(timeout=args.timeout).text(args.query,backend=backend,max_results=args.max_results)
            for row in rows or ():
                try:
                    url=result_url(row)
                    key=url_key(url)
                    if key in seen:
                        counts['duplicate']+=1; continue
                    seen.add(key)
                    print('  OK:',urlsplit(url).hostname)
                    counts['accepted']+=1
                except (ValueError,TypeError,KeyError) as exc:
                    counts['rejected']+=1
                    print('  REJECTED:',str(exc),'| fields:',','.join(sorted(row)) if isinstance(row,dict) else type(row).__name__)
        except Exception as exc:
            error=type(exc).__name__
            print('  FAILED:',error)
        elapsed=time.perf_counter()-start
        print('Counts:',dict(counts),'| elapsed:',f'{elapsed:.2f}s')
        summary.append((backend,counts['accepted'],counts['rejected'],counts['duplicate'],elapsed,error))
    print('\nSummary (requested backend; actual upstream provider is not independently verified):')
    print('backend       accepted rejected duplicate seconds error')
    for b,a,r,d,t,e in summary:
        print(f'{b:<13} {a:>8} {r:>8} {d:>9} {t:>7.2f} {e}')

if __name__=='__main__': main()
