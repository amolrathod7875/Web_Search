"""Compact, novelty-aware evidence selection for live web research (no vector store)."""
import os
import re
from collections import Counter
from evidence import tokenize, split_passages, bm25_matrix
from reranker import score_pairs, validate_scores
from token_budget import count, packed


def evidence_view(sources):
    return [{'id':s['id'], 'title':s['title'][:160], 'url':s['url'],
             'published':s.get('published_date'), 'modified':s.get('modified_date'),
             'passages':[{'id':p['id'],'text':p['text']} for p in s['passages']]}
            for s in sources]


def select_compact(question, objectives, sources, mode, *, previous=(), scorer=None):
    """Choose complete small passages against the final prompt budget, not before it."""
    limit = min(int(os.getenv('WEB_V16_EVIDENCE_TOKENS','1400')),
                int(os.getenv('WEB_EVIDENCE_TOKEN_BUDGET','2200')))
    if limit < 256: raise ValueError('Evidence budget too small')
    candidates=[]; seen=set()
    for s in sources:
        for j,text in enumerate(split_passages(s['content'], max_words=80, overlap=12),1):
            tokens=tokenize(text)
            key=' '.join(text.casefold().split())
            if len(tokens)<8 or key in seen: continue
            seen.add(key)
            candidates.append({'source':s,'id':f"{s['id']}:{j}",'text':text,'tokens':tokens})
    if not candidates: return [], 'bm25'
    qs=list(dict.fromkeys([question,*objectives]))[:6]
    lex=bm25_matrix(candidates,qs)
    # Per-objective normalization makes distinct facets comparable.
    scaled=[[x/m if m>0 else 0 for x in row] for row,m in ((r,max(r)) for r in lex)]
    relevance=[max(row[i] for row in scaled) for i in range(len(candidates))]
    backend='bm25'; reranked=set()
    policy=os.getenv('WEB_V16_RERANK','adaptive').lower()
    use_bge=(policy=='always' or (policy=='adaptive' and mode=='deep')) and os.getenv('WEB_RERANKER','bge').lower()!='off'
    if use_bge or scorer is not None:
        pool=[]
        # Reserve one candidate per facet, then fill the single-question BGE shortlist.
        for row in scaled:
            i=max(range(len(candidates)),key=lambda j:row[j])
            if row[i]>0 and i not in pool: pool.append(i)
        for i in sorted(range(len(candidates)),key=lambda j:(-relevance[j],j)):
            if len(pool)>=12: break
            if i not in pool: pool.append(i)
        try:
            scores=validate_scores((scorer or score_pairs)([(question,candidates[i]['text']) for i in pool]),len(pool))
            for i,score in zip(pool,scores): relevance[i]=.6*relevance[i]+.4*score
            backend='bge' if scorer is None else 'custom'
            reranked=set(pool)
        except Exception as exc: print('V16 reranker fallback:',type(exc).__name__)
    chosen=[]; chosen_ids=set(); counts=Counter(); old_ids={p['id'] for s in previous for p in s['passages']}
    def materialize(indices):
        grouped={}
        for i in indices:
            c=candidates[i]; s=c['source']; row=grouped.setdefault(s['id'],{**s,'passages':[]})
            row['passages'].append({'id':c['id'],'text':c['text']})
        for row in grouped.values():
            row['content']='\n\n---\n\n'.join(p['text'] for p in row['passages']); row['passage_count']=len(row['passages']); row['evidence_backend']=backend
        return list(grouped.values())
    def add(i):
        c=candidates[i]; sid=c['source']['id']
        if c['id'] in chosen_ids or counts[sid]>=4 or relevance[i]<=0: return False
        if count(packed(evidence_view(materialize([*chosen,i]))))>limit: return False
        chosen.append(i); chosen_ids.add(c['id']); counts[sid]+=1; return True
    # Reserve evidence for each actual objective before broad relevance fills the budget.
    for row in scaled[1:] or scaled[:1]:
        if any(row[i]>=.7 for i in chosen): continue
        for i in sorted(range(len(candidates)),key=lambda i:(-row[i], i not in reranked if reranked else False,-relevance[i],i)):
            if row[i]<=0: break
            if add(i): break
    def priority(i):
        words=set(candidates[i]['tokens'])
        redundancy=max((len(words & set(candidates[j]['tokens']))/max(1,len(words | set(candidates[j]['tokens']))) for j in chosen),default=0)
        return relevance[i]-.45*redundancy-.12*counts[candidates[i]['source']['id']]+(.08 if candidates[i]['id'] not in old_ids else 0)
    while len(chosen)<10:
        if not any(add(i) for i in sorted(range(len(candidates)),key=lambda i:(i not in reranked if reranked else False,-priority(i),i))): break
    result=materialize(chosen)
    print(f'V16 evidence: {len(chosen)}/{len(candidates)} passages | {count(packed(evidence_view(result)))}/{limit} estimated tokens | {backend}')
    return result,backend
