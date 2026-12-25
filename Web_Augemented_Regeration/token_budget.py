"""Bound Groq request sizes; keep evidence snapshots identical across audits."""
import asyncio
import json
import os
import re
import time
from functools import lru_cache
from types import SimpleNamespace


class TokenBudgetError(RuntimeError):
    pass


class DailyQuotaError(RuntimeError):
    """Provider reported a daily quota exhaustion, not a transient TPM error."""
    status_code = 429


# Per-model process-local cooldown. No credentials or provider bodies are stored.
_daily_cooldowns = {}


def daily_quota_message(model):
    remaining = _daily_cooldowns.get(model, 0) - time.monotonic()
    if remaining <= 0:
        _daily_cooldowns.pop(model, None)
        return None
    return (f'Groq daily quota exhausted for {model}. '
            f'Provider cooldown: approximately {int(remaining)+1}s remaining. '
            'Check your API limits; no verified answer can be generated.')


def daily_limit_delay(exc):
    if getattr(exc, 'status_code', None) != 429:
        return None
    body = getattr(exc, 'body', None)
    # Inspect locally only, never log the raw provider response.
    text = (str(body or '') + ' ' + str(exc)).lower()
    if not re.search(r'requests? per day|tokens? per day|\b(?:rpd|tpd)\b', text):
        return None
    headers = getattr(getattr(exc, 'response', None), 'headers', {}) or {}
    try:
        delay = float(headers.get('retry-after', ''))
        if 0 < delay < float('inf'):
            return delay
    except (TypeError, ValueError):
        pass
    match = re.search(r'try again in\s+((?:\d+(?:\.\d+)?\s*[dhms]\s*)+)', text)
    if match:
        units = {'d':86400, 'h':3600, 'm':60, 's':1}
        delay = sum(float(n)*units[u] for n,u in re.findall(r'(\d+(?:\.\d+)?)\s*([dhms])', match[1]))
        if delay > 0:
            return delay
    # No reset information: temporary cooldown, then allow a fresh probe.
    return 60.0


def setting(name, default, minimum):
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


@lru_cache(maxsize=1)
def encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding('o200k_base')
    except Exception:
        # Conservative UTF-8 byte bound when tokenizer unavailable.
        print('Token counter: conservative UTF-8 byte fallback; install tiktoken for better evidence capacity.')
        return None


def count(text):
    enc = encoder()
    return len(enc.encode_ordinary(text)) if enc else len(text.encode('utf-8'))


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def input_estimate(messages, model):
    # Ordinary o200k tokens approximate GPT-OSS; reserve chat-template overhead.
    # For other models, use conservative byte count rather than claiming exactness.
    raw = packed(messages)
    n = count(raw) if 'gpt-oss' in model else len(raw.encode('utf-8'))
    return n + 384 + 16 * len(messages)


async def budgeted_create(create, **kwargs):
    model = kwargs.get('model', '')
    blocked = daily_quota_message(model)
    if blocked:
        raise DailyQuotaError(blocked)
    limit = setting('WEB_REQUEST_TOKEN_BUDGET', 7000, 1000)
    max_output = setting('WEB_MAX_COMPLETION_TOKENS', 2400, 256)
    prompt = input_estimate(kwargs['messages'], kwargs.get('model',''))
    requested = kwargs.get('max_completion_tokens', max_output)
    output = min(requested, max_output, limit - prompt)
    if output < min(requested, 512):
        raise TokenBudgetError(f'Input estimate {prompt} leaves insufficient completion space under request budget {limit}; reduce evidence or conversation history.')
    kwargs['max_completion_tokens'] = output
    if os.getenv('WEB_TOKEN_DEBUG','1') == '1':
        print(f'Token budget: estimated input {prompt} + completion cap {output} = {prompt+output}/{limit}')
    retries = setting('WEB_RATE_LIMIT_RETRIES', 2, 0)
    for attempt in range(retries+1):
        try:
            return await create(**kwargs)
        except Exception as exc:
            delay = daily_limit_delay(exc)
            if delay is not None:
                _daily_cooldowns[model] = time.monotonic() + delay
                raise DailyQuotaError(daily_quota_message(model) or 'Groq daily quota exhausted.') from None
            # A 413 is not fixed by waiting. Never resend the same oversized input.
            if getattr(exc,'status_code',None) != 429 or attempt >= retries:
                raise
            headers = getattr(getattr(exc,'response',None),'headers',{}) or {}
            try:
                delay = float(headers.get('retry-after',''))
            except (TypeError, ValueError):
                raise exc  # no server-provided retry interval; surface error
            if not 0 <= delay <= 60:
                raise
            print(f'Groq HTTP 429: provider requested a {delay:.1f}s retry delay.')
            await asyncio.sleep(delay + .1)


def budget_client(raw):
    # All existing chat calls, including ranking, planning and streaming,
    # share the guard. No changes to provider credentials or model identity.
    async def create(**kwargs):
        return await budgeted_create(raw.chat.completions.create, **kwargs)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _view(sources):
    # Approximate the larger audit representation: per-passage provenance.
    return [{'source_id':s['id'], 'passage_id':p['id'], 'text':p['text'],
             'title':s['title'], 'url':s['url'],
             'published_date':s.get('published_date'),
             'modified_date':s.get('modified_date'), 'date_status':s.get('date_status')}
            for s in sources for p in s['passages']]


def evidence_cost(sources):
    # Include source metadata used in build_context, and audit JSON overhead.
    meta = [{k:s.get(k) for k in ('id','title','url','published_date','modified_date','retrieved_at','date_status','date_evidence','date_warnings','domain','source_hint')} for s in sources]
    return max(count(packed(_view(sources))), count(packed(meta))+sum(count(s['content']) for s in sources))


def budget_evidence(sources, pins=(), *, limit=None):
    """Keep whole passages, stable IDs and pinned conflicts, without editing quotes."""
    limit = setting('WEB_EVIDENCE_TOKEN_BUDGET', 2200, 256) if limit is None else limit
    rows=[]
    for s in sources:
        passages=s.get('passages') or [{'id':f"{s['id']}:1",'text':s['content']}]
        if any('text' not in p for p in passages):
            passages=[{'id':f"{s['id']}:1",'text':s['content']}]
        rows.extend((s,p) for p in passages)
    mandatory=set(pins) & {p['id'] for _,p in rows}
    # Reserve sources first, then fill by passage score; preserve original order.
    ranked=sorted(rows,key=lambda sp: -sp[1].get('rank_score',0))
    chosen=set()
    def materialize(ids):
        out=[]
        for s in sources:
            ps=[p for src,p in rows if src['id']==s['id'] and p['id'] in ids]
            if ps:
                out.append({**s,'passages':ps,'passage_count':len(ps),
                            'content':'\n\n---\n\n'.join(p['text'] for p in ps)})
        return out
    if mandatory:
        chosen.update(mandatory)
        if evidence_cost(materialize(chosen)) > limit:
            raise TokenBudgetError('Pinned contradiction evidence exceeds the evidence budget; cannot safely drop it.')
    def add(p):
        trial=chosen | {p['id']}
        if evidence_cost(materialize(trial)) <= limit:
            chosen.add(p['id'])
    for s in sources:
        if not any(src['id']==s['id'] and p['id'] in chosen for src,p in rows):
            for src,p in ranked:
                if src['id']==s['id']:
                    add(p)
                    if p['id'] in chosen: break
    for _,p in ranked:
        if p['id'] not in chosen: add(p)
    result=materialize(chosen)
    if rows and not result:
        raise TokenBudgetError('No complete evidence passage fits the configured evidence budget.')
    print(f'Budgeted evidence: {len(chosen)}/{len(rows)} passages | estimated {evidence_cost(result)}/{limit} tokens')
    return result
