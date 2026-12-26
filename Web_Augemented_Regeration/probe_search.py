"""Inspect actual DDGS responses without importing Groq or calling an LLM."""
import argparse
from collections import Counter
from importlib.metadata import version
from urllib.parse import urlsplit
from ddgs import DDGS
from web_urls import result_url


def main():
    p=argparse.ArgumentParser()
    p.add_argument('query')
    p.add_argument('--backends', default='auto,mojeek,yahoo,google,bing,brave,duckduckgo')
    args=p.parse_args()
    print('DDGS version:',version('ddgs'))
    for backend in dict.fromkeys(x.strip() for x in args.backends.split(',') if x.strip()):
        print('\nBackend requested:',backend,flush=True)
        try:
            rows=DDGS(timeout=12).text(args.query,backend=backend,max_results=5)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:200]);continue
        counts=Counter()
        for row in rows:
            try:
                url=result_url(row)
                print('  OK:',urlsplit(url).hostname)
                counts['accepted']+=1
            except (ValueError,TypeError) as exc:
                counts['rejected']+=1
                print('  REJECTED:',str(exc),'| fields:',','.join(sorted(row)) if isinstance(row,dict) else type(row).__name__)
        print('Counts:',dict(counts))

if __name__=='__main__': main()
