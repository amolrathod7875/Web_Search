"""Conservative, provenance-aware dates. Metadata is publisher-asserted, not verified."""
import json
import re
from datetime import date, datetime, timezone, timedelta
from html.parser import HTMLParser
from urllib.parse import urlsplit

FIELDS = {'article:published_time':'published', 'og:published_time':'published',
          'datepublished':'published', 'date_published':'published',
          'citation_publication_date':'published', 'article:modified_time':'modified',
          'og:updated_time':'modified', 'datemodified':'modified', 'date_modified':'modified'}
ARTICLE_TYPES = {'article','newsarticle','blogposting','report','techarticle','scholarlyarticle','analysisnewsarticle','reviewnewsarticle'}


def temporal_window(question):
    """Supplemental discovery hint only, never a fact or an applicability rule."""
    q = question.casefold()
    # Historical ranges and explicitly retrospective questions need archive coverage.
    if re.search(r'\b(?:as of|back in|between|before|during|in the year)\b', q) or re.search(r'\b(?:in|on|since)\s+(?:\d{4}|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d)', q):
        return None
    if re.search(r'\b(today|yesterday|breaking|this week|past week|last week|last 7 days)\b', q):
        return 'w'  # allow timezone boundaries and reporting delays
    if re.search(r'\b(this month|last month|past month|last 30 days)\b', q):
        return 'm'
    if re.search(r'\b(this year|past year|last year|last 12 months)\b', q):
        return 'y'
    if re.search(r'\b(latest|current|currently|recent|newest|right now|up.to.date|present.day)\b', q):
        return 'y'  # broad, because current documentation may be older
    return None


def parse_date(value):
    if not isinstance(value,str):
        return None
    value = value.strip()
    # Full ISO date or ISO datetime only. No ambiguous numeric or relative dates.
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:[Zz]|[+-]\d{2}:?\d{2})?)?', value):
        return None
    try:
        if len(value)>10:
            return datetime.fromisoformat(value.replace('Z','+00:00').replace('z','+00:00')).date().isoformat()
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


class DateHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.records=[]; self.ld=[]; self.active=False; self.parts=[]; self.size=0
    def add(self, kind, raw, origin):
        parsed=parse_date(raw)
        if parsed:
            row={'kind':kind,'date':parsed,'origin':origin}
            if row not in self.records and len(self.records)<40:
                self.records.append(row)
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if tag=='meta':
            name=(a.get('property') or a.get('name') or a.get('itemprop') or '').casefold()
            if name in FIELDS:
                self.add(FIELDS[name],a.get('content'), 'meta:'+name)
        if tag=='script' and (a.get('type') or '').casefold()=='application/ld+json':
            self.active=True; self.parts=[]; self.size=0
    def handle_data(self,data):
        if self.active and self.size+len(data)<=300000:
            self.parts.append(data); self.size+=len(data)
        elif self.active:
            self.active=False; self.parts=[]
    def handle_endtag(self,tag):
        if tag=='script' and self.active:
            self.active=False
            try:
                self.ld.append(json.loads(''.join(self.parts)))
            except (ValueError, RecursionError):
                pass


def article_nodes(value):
    # Only top-level objects and @graph/mainEntity, not nested related articles.
    queue=list(value) if isinstance(value,list) else [value]
    for _ in range(100):
        if not queue: break
        node=queue.pop(0)
        if not isinstance(node,dict): continue
        types=node.get('@type',[])
        if isinstance(types,str): types=[types]
        if isinstance(types,list) and any(isinstance(t,str) and t.rsplit('/',1)[-1].casefold() in ARTICLE_TYPES for t in types):
            yield node
        for k in ('@graph','mainEntity'):
            child=node.get(k)
            if isinstance(child,list): queue.extend(child[:100])
            elif isinstance(child,dict): queue.append(child)


def extract_dates(html, metadata=None, today=None):
    today=today or datetime.now(timezone.utc).date()
    parser=DateHTML()
    if isinstance(html,str):
        try: parser.feed(html[:4_000_000]); parser.close()
        except (ValueError, RecursionError): pass
    nodes=[n for ld in parser.ld for n in article_nodes(ld)]
    # Multiple article objects can be recommendations or listings: do not guess.
    if len(nodes)==1:
        for field,kind in [('datePublished','published'),('dateModified','modified')]:
            parser.add(kind,nodes[0].get(field),'jsonld:'+field)
    if isinstance(metadata,dict):
        for key,value in metadata.items():
            if isinstance(key,str) and key.casefold() in FIELDS:
                parser.add(FIELDS[key.casefold()],value,'crawler_metadata:'+key.casefold())
    result={'date_evidence':parser.records,'date_warnings':[]}
    for kind,key in [('published','published_date'),('modified','modified_date')]:
        values={r['date'] for r in parser.records if r['kind']==kind}
        if len(values)>1: result['date_warnings'].append('conflicting '+kind+' dates')
        if any(date.fromisoformat(v)>today+timedelta(days=1) for v in values):
            result['date_warnings'].append('future '+kind+' date')
        result[key]=next(iter(values)) if len(values)==1 and not any(date.fromisoformat(v)>today+timedelta(days=1) for v in values) else None
    if result['published_date'] and result['modified_date'] and result['modified_date']<result['published_date']:
        result['date_warnings'].append('modified before publication')
        result['modified_date']=None
    return result


def source_host(url):
    try:
        host=(urlsplit(url).hostname or '').lower().rstrip('.')
        return host[4:] if host.startswith('www.') else host
    except (TypeError,ValueError):
        return ''


def source_metadata(result, url, retrieved_at=None):
    retrieved_at=retrieved_at or datetime.now(timezone.utc).isoformat()
    dates=extract_dates(getattr(result,'html',None),getattr(result,'metadata',None))
    # Retrieval time is when this result was received, not proof of a fresh server fetch.
    return {**dates,'retrieved_at':retrieved_at,'domain':source_host(url),
            'date_status':'publisher_asserted' if dates['published_date'] or dates['modified_date'] else 'unknown'}
