"""Weak provenance signals; never treat a domain as proof of correctness."""
from freshness import source_host


def source_hint(url):
    host=source_host(url)
    if host.endswith(('.gov','.gov.in','.gov.uk','.gov.au','.gov.ca','.gc.ca')):
        return 'government-domain hint; verify agency, jurisdiction and applicable document'
    if host.endswith(('.edu','.ac.uk','.ac.in','.edu.au')):
        return 'academic-domain hint; distinguish research from opinion or student content'
    return 'unclassified; assess authorship, primary evidence and applicability'


def choose_diverse(ranked, selected, top_k=5):
    """Preserve reserved coverage; prefer distinct hosts for remaining comparable slots.
    Same host is not necessarily the same author; distinct hosts are not independent proof.
    """
    chosen=list(selected[:top_k]); seen={source_host(r['url']) for r in chosen}
    remaining=[r for r in ranked if r not in chosen]
    while remaining and len(chosen)<top_k:
        best=remaining[0]
        score=best.get('score')
        if isinstance(score,(int,float)):
            candidate=next((r for r in remaining if source_host(r['url']) not in seen and isinstance(r.get('score'),(int,float)) and r['score']>=score-5),None)
            if candidate is not None: best=candidate
        chosen.append(best); remaining.remove(best); seen.add(source_host(best['url']))
    return chosen
