"""Compact, novelty-aware evidence selection for live web research (no vector store)."""
import os
import re
from collections import Counter
from urllib.parse import urlsplit
from evidence import tokenize, bm25_matrix
from reranker import score_pairs, validate_scores
from token_budget import count, packed


def context_passages(text, target_words=60, max_words=90, overlap=22):
    """Contiguous, stable windows; prefer sentence/paragraph ends and retain lead-ins.

    No generated heading prefixes or synthetic evidence. The overlap is in words;
    short section headings and colon-ended introductions prefer following content.
    Long unbroken paragraphs have a hard word cap.
    """
    if not 0 < overlap < target_words <= max_words:
        raise ValueError('Invalid context window sizes')
    words=list(re.finditer(r'\S+', text)); n=len(words)
    if not n: return []
    strengths={}; leads=set()
    for i in range(1,n):
        gap=text[words[i-1].end():words[i].start()]
        prev=words[i-1].group()
        if '\n' in gap:
            line=text[text.rfind('\n',0,words[i-1].start())+1:words[i-1].end()].strip()
            if prev.endswith(':') or re.match(r'^#{1,6}\s',line):
                # Avoid ending on a heading or lead-in; next window can start at it.
                start_line=text.rfind('\n',0,words[i-1].start())+1
                j=i-1
                while j>0 and words[j-1].start()>=start_line: j-=1
                leads.add(j)
                continue
            strengths[i]=3 if '\n\n' in gap else 2
        elif re.search(r'[.!?]["\')\]]?$',prev):
            strengths[i]=1
    out=[]; start=0
    while start<n:
        hard=min(n,start+max_words)
        if hard==n: end=n
        else:
            lo=min(hard,start+max(20,target_words-18))
            hi=min(hard,start+target_words+18)
            choices=[i for i in range(lo,hi+1) if i in strengths]
            end=max(choices,key=lambda i:(strengths[i]*7-abs(i-start-target_words),i)) if choices else min(hard,start+target_words)
            # If a heading/lead-in is near the tail, prefer a full following sentence.
            near=[j for j in leads if end-12<=j<end]
            if near:
                after=[i for i in range(end+1,hard+1) if i in strengths and i-max(near)>=18]
                end=after[0] if after else hard
        out.append(text[words[start].start():words[end-1].end()])
        if end==n: break
        ideal=max(start+1,end-overlap)
        lead_options=[j for j in leads if max(start+1,ideal-12)<=j<=end-5]
        boundaries=[i for i in range(max(start+1,ideal-10),min(end,ideal+10)+1) if i in strengths]
        next_start=(max(lead_options) if lead_options else min(boundaries,key=lambda i:(abs(i-ideal),-strengths[i])) if boundaries else ideal)
        start=max(start+1,min(end,next_start))
    return out


def evidence_view(sources):
    return [{'id':s['id'], 'title':s['title'][:160], 'url':s['url'],
             'published':s.get('published_date'), 'modified':s.get('modified_date'),
             'passages':[{'id':p['id'],'text':p['text']} for p in s['passages']]}
            for s in sources]


def document_hint(url):
    """Weak URL-shape preference, NOT verified authorship or authority."""
    parts=urlsplit(url); host=(parts.hostname or '').lower(); path=parts.path.lower()
    if host in ('arxiv.org','www.arxiv.org','doi.org','openreview.net','aclanthology.org'):
        return 1
    if host.startswith(('docs.','developer.','developers.','learn.')) or re.search(r'/(?:docs|documentation|reference|tutorials?)(?:/|$)',path):
        return 1
    if host=='huggingface.co' and len(path.strip('/').split('/'))==2:
        return 1
    return 0


def select_compact(question, objectives, sources, mode, *, previous=(), required=(), scorer=None, rank_cache=None):
    """Choose complete small passages against the final prompt budget, not before it."""
    limit = min(int(os.getenv('WEB_V16_EVIDENCE_TOKENS','2000')),
                int(os.getenv('WEB_EVIDENCE_TOKEN_BUDGET','2200')))
    if limit < 256: raise ValueError('Evidence budget too small')
    candidates=[]; seen=set()
    # Preserve already reviewed passage IDs when identical text reappears in
    # a newly crawled source. Otherwise prefer a document-like provenance
    # for identical cross-site text; whitespace-only variants are duplicates.
    required_ids=set(required)
    pinned_sources={s['id'] for s in previous for p in s['passages'] if p['id'] in required_ids}
    ordered=sorted(sources,key=lambda s:(s['id'] not in pinned_sources,-document_hint(s['url'])))
    for s in ordered:
        for j,text in enumerate(context_passages(s['content']),1):
            tokens=tokenize(text)
            key=' '.join(text.casefold().split())
            if len(tokens)<8 or key in seen: continue
            seen.add(key)
            candidates.append({'source':s,'id':f"{s['id']}:{j}",'text':text,'tokens':tokens})
    if not candidates: return [], 'bm25'
    qs=list(dict.fromkeys([question,*objectives]))[:9]
    lex=bm25_matrix(candidates,qs)
    # Per-objective normalization makes distinct facets comparable.
    scaled=[[x/m if m>0 else 0 for x in row] for row,m in ((r,max(r)) for r in lex)]
    # Facet coverage is not the same as a high relative BM25 score: a
    # single shared term should not reserve the only evidence for a facet.
    termsets=[set(c['tokens']) for c in candidates]
    facet_terms=[set(tokenize(q)) for q in qs]
    for j, terms in enumerate(facet_terms):
        if terms:
            for i, words in enumerate(termsets):
                scaled[j][i] *= .35 + .65*len(words & terms)/len(terms)
    relevance=[max(row[i] for row in scaled) for i in range(len(candidates))]
    hints=[document_hint(c['source']['url']) for c in candidates]
    backend='bm25'; reranked=set()
    policy=os.getenv('WEB_V16_RERANK','adaptive').lower()
    device=os.getenv('WEB_RERANKER_DEVICE','cpu').lower()
    use_bge=(policy=='always' or (policy=='adaptive' and mode=='deep' and device.startswith('cuda'))) and os.getenv('WEB_RERANKER','bge').lower()!='off'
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
            pairs=[(question,candidates[i]['text']) for i in pool]
            cache=rank_cache if rank_cache is not None else {}
            fresh=[pair for pair in pairs if pair not in cache]
            if fresh:
                cache.update(zip(fresh,validate_scores((scorer or score_pairs)(fresh),len(fresh))))
            scores=[cache[pair] for pair in pairs]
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
    def add(i, *, budget=limit, pinned=False):
        c=candidates[i]; sid=c['source']['id']
        if len(chosen)>=12 or c['id'] in chosen_ids or counts[sid]>=4 or (relevance[i]<=0 and not pinned): return False
        if count(packed(evidence_view(materialize([*chosen,i]))))>budget: return False
        chosen.append(i); chosen_ids.add(c['id']); counts[sid]+=1; return True
    # Keep prior supported references only if they are exact original passages.
    # Cap pins so the recovery still has room for missing information.
    previous_text={p['id']:p['text'] for row in previous for p in row['passages']}
    by_id={c['id']:i for i,c in enumerate(candidates)}
    for pid in dict.fromkeys(required):
        i=by_id.get(pid)
        if i is not None and previous_text.get(pid)==candidates[i]['text']:
            add(i,budget=int(limit*.55),pinned=True)
    # Reserve evidence for each actual objective before broad relevance fills the budget.
    for row in scaled[1:] or scaled[:1]:
        if any(row[i]>=.85 for i in chosen): continue
        for i in sorted(range(len(candidates)),key=lambda i:(-row[i], i not in reranked if reranked else False,-relevance[i],-hints[i],i)):
            if row[i]<=0: break
            if add(i): break
    def priority(i):
        words=termsets[i]
        redundancy=max((len(words & termsets[j])/max(1,len(words | termsets[j])) for j in chosen),default=0)
        return relevance[i]-.45*redundancy-.12*counts[candidates[i]['source']['id']]+(.08 if candidates[i]['id'] not in old_ids else 0)+.025*hints[i]
    while len(chosen)<12:
        if not any(add(i) for i in sorted(range(len(candidates)),key=lambda i:(i not in reranked if reranked else False,-priority(i),i))): break
    result=materialize(chosen)
    print(f'Evidence: {len(chosen)}/{len(candidates)} passages | {count(packed(evidence_view(result)))}/{limit} estimated tokens | {backend}')
    return result,backend
