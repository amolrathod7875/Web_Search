"""Task-based JSON calls. One authorized Cohere key, no key rotation.

The Cohere V2 REST endpoint is used directly to avoid new SDK dependencies.
Provider payloads, keys and response bodies are never printed.
"""
import asyncio
import json
import os
import urllib.error
import urllib.request
from token_budget import packed

COHERE_URL = 'https://api.cohere.com/v2/chat'


class ProviderError(RuntimeError):
    def __init__(self, message, *, status=None, retryable=False):
        super().__init__(message)
        self.status_code = status
        self.retryable = retryable


def provider_for(task):
    field = {'planning':'PLANNER', 'generation':'GENERATOR', 'verification':'VERIFIER'}[task]
    provider = os.getenv(f'WEB_{field}_PROVIDER','groq').strip().lower()
    if provider not in ('groq','cohere'):
        raise ProviderError('Invalid task provider configuration.')
    # Verification remains on the stronger model until independently evaluated.
    if task == 'verification' and provider != 'groq':
        raise ProviderError('Verification must use Groq in this release.')
    return provider


def _log_usage(task, provider, input_tokens, output_tokens):
    if os.getenv('WEB_PROVIDER_DEBUG','1') != '1':
        return
    def safe(n):
        return str(n) if type(n) is int and n >= 0 else 'unknown'
    print(f'LLM {task}: {provider} | input tokens={safe(input_tokens)} | output tokens={safe(output_tokens)}')


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Do not forward the authorization header to a redirect destination.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def cohere_request(prompt, payload, cap):
    key = os.getenv('COHERE_API_KEY','').strip()
    if not key or key == 'your_key':
        raise ProviderError('COHERE_API_KEY is missing; configure one authorized key.')
    model = os.getenv('COHERE_MODEL','command-r7b-12-2024')
    data = {'model':model,'messages':[{'role':'system','content':prompt},
            {'role':'user','content':packed(payload)}], 'temperature':0,
            'max_tokens':min(cap,4000),'response_format':{'type':'json_object'}}
    req = urllib.request.Request(COHERE_URL, data=packed(data).encode('utf-8'),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json',
                 'Accept':'application/json'},method='POST')
    try:
        with urllib.request.build_opener(_NoRedirect()).open(req,timeout=10) as response:
            raw = response.read(1_000_001)
    except urllib.error.HTTPError as exc:
        status = exc.code
        raise ProviderError('Cohere HTTP request failed.',status=status,
                            retryable=status == 429 or 500 <= status < 600) from None
    except (urllib.error.URLError,TimeoutError,OSError):
        raise ProviderError('Cohere connection failed.',retryable=True) from None
    try:
        if len(raw)>1_000_000: raise ValueError('response too large')
        result=json.loads(raw)
        if str(result.get('finish_reason','')).upper() != 'COMPLETE':
            raise ValueError('incomplete response')
        content=result['message']['content']
        text=''.join(x['text'] for x in content if x.get('type')=='text')
        parsed=json.loads(text)
        if not isinstance(parsed,dict): raise ValueError('JSON object required')
        meta=result.get('meta') or {}
        tokens=(result.get('usage') or {}).get('tokens') or meta.get('tokens') or {}
        return parsed,tokens.get('input_tokens'),tokens.get('output_tokens')
    except (ValueError,KeyError,TypeError,AttributeError):
        raise ProviderError('Cohere returned incomplete or invalid structured JSON.',retryable=True) from None


def _plan_shape(value):
    """Cheap envelope check before accepting a Cohere planner response."""
    return (isinstance(value,dict) and isinstance(value.get('clarification',''),str)
        and (value.get('clarification','').strip().endswith('?') or
            (isinstance(value.get('query'),str) and bool(value['query'].strip())
             and len(value['query'])<=1000 and value.get('mode') in ('quick','smart','deep')
             and isinstance(value.get('objectives'),list)
             and all(isinstance(x,str) for x in value['objectives'])
             and isinstance(value.get('queries'),list)
             and any(isinstance(x,str) and x.strip() and len(x)<=400 for x in value['queries']))))


async def route_json(task,prompt,payload,cap,groq_call):
    provider=provider_for(task)
    if provider=='cohere':
        try:
            print(f'LLM route: {task} -> Cohere')
            result,i,o=await asyncio.to_thread(cohere_request,prompt,payload,cap)
            _log_usage(task,'cohere',i,o)
            if task=='planning' and not _plan_shape(result):
                raise ProviderError('Cohere planning envelope invalid.',retryable=True)
            return result
        except ProviderError as exc:
            # One cross-provider fallback, never to another Cohere account.
            if (not exc.retryable or os.getenv('WEB_LLM_FALLBACK','1')!='1' or
                    (task=='planning' and payload.get('local_plan_available') is True)):
                raise
            print(f'LLM fallback: {task} -> Groq (Cohere unavailable or invalid response)')
    print(f'LLM route: {task} -> Groq')
    result,i,o=await groq_call(prompt,payload,cap)
    _log_usage(task,'groq',i,o)
    return result
