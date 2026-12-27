"""Offline regression tests for provider daily quota and DDGS redirect stubs."""
import importlib
import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch
import token_budget as tb
from web_urls import clean_url, usable_page


class DailyLimit(Exception):
    status_code = 429
    body = {'error':{'message':'Rate limit reached on requests per day (RPD): Limit 100, Used 100. Please try again in 14m24s.'}}
    response = types.SimpleNamespace(headers={})


class DailyQuotaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tb._daily_cooldowns.clear()
        self.addCleanup(tb._daily_cooldowns.clear)
        self.kw = {'model':'openai/gpt-oss-120b','messages':[{'role':'user','content':'query'}], 'max_completion_tokens':512}

    async def test_daily_exhaustion_blocks_further_calls(self):
        api = AsyncMock(side_effect=DailyLimit())
        with patch('token_budget.input_estimate',return_value=500), patch('token_budget.time.monotonic',return_value=100), patch('token_budget.asyncio.sleep',AsyncMock()) as sleep:
            for _ in range(3):
                with self.assertRaises(tb.DailyQuotaError):
                    await tb.budgeted_create(api,**self.kw)
            self.assertEqual(api.await_count,1)
            sleep.assert_not_awaited()
            self.assertIn('865s',tb.daily_quota_message(self.kw['model']))

    async def test_after_provider_reset_probe_allowed(self):
        api=AsyncMock(side_effect=[DailyLimit(),'ok'])
        with patch('token_budget.input_estimate',return_value=500),patch('token_budget.time.monotonic',return_value=100):
            with self.assertRaises(tb.DailyQuotaError): await tb.budgeted_create(api,**self.kw)
        with patch('token_budget.input_estimate',return_value=500),patch('token_budget.time.monotonic',return_value=965):
            self.assertEqual(await tb.budgeted_create(api,**self.kw),'ok')

    def test_daily_vs_minute_limit(self):
        self.assertEqual(tb.daily_limit_delay(DailyLimit()),864)
        class MinuteLimit(Exception): status_code=429
        self.assertIsNone(tb.daily_limit_delay(MinuteLimit('tokens per minute (TPM)')))

    async def test_agent_stops_before_search_after_rewrite_quota(self):
        fake_llm=types.SimpleNamespace(MODEL=self.kw['model'],client=object(),build_context=lambda s:'',generate_answer=AsyncMock())
        async def rewrite(q):
            tb._daily_cooldowns[self.kw['model']]=tb.time.monotonic()+60
            return q  # legacy rewriting swallows provider errors
        search=AsyncMock()
        mods={'llm':fake_llm,'query':types.SimpleNamespace(rewrite_query=rewrite),
            'search':types.SimpleNamespace(multi_query_search=search),'ranking':types.SimpleNamespace(rank_websites=AsyncMock()),
            'crawl':types.SimpleNamespace(crawl_web=AsyncMock()),
            'verification':types.SimpleNamespace(verify_and_repair=AsyncMock(),verify_partial=AsyncMock())}
        with patch.dict(sys.modules,mods):
            sys.modules.pop('agent',None)
            agent=importlib.import_module('agent')
            with patch.object(agent,'plan_initial_queries',AsyncMock()) as plan:
                result=await agent.run_agent('Why does RAG reduce hallucinations?',3)
                plan.assert_not_awaited()
            search.assert_not_awaited()
            self.assertFalse(result['verified'])
            self.assertEqual(result['rounds'],0)
            self.assertIn('daily quota exhausted',result['answer'])


class URLs(unittest.TestCase):
    def test_opaque_redirect_rejected(self):
        for url in ('https://duckduckgo.com/go/v1/token','https://www.duckduckgo.com/go/v1/token','/go/v1/token'):
            with self.assertRaises(ValueError): clean_url(url)
    def test_known_destination_unwrapped(self):
        self.assertEqual(clean_url('https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Farticle'),'https://example.org/article')
    def test_short_stubs_and_final_wrapper_rejected(self):
        self.assertFalse(usable_page('https://example.org','Enable JavaScript to continue.'))
        self.assertFalse(usable_page('https://duckduckgo.com/go/v1/x','article '*80))
        self.assertTrue(usable_page('https://example.org','Retrieval augmented generation uses external evidence to provide context for the answer.'))


TEST_REGISTRY = {'text':{name:object() for name in ('brave','duckduckgo','grokipedia','mojeek','startpage','wikipedia','yahoo')}}


def fake_ddgs(text):
    return {'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text)),
            'ddgs.ddgs':types.SimpleNamespace(ENGINES=TEST_REGISTRY)}


class SearchFallback(unittest.IsolatedAsyncioTestCase):
    async def test_alternate_backend_used_on_opaque_results(self):
        text=Mock(side_effect=[[{'href':'https://duckduckgo.com/go/v1/token','title':'bad'}],[{'href':'https://example.org/article','title':'RAG','body':'evidence'}]])
        with patch.dict(sys.modules,fake_ddgs(text)), patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'startpage'}):
            sys.modules.pop('search',None)
            search=importlib.import_module('search')
            out=await search.search_web('RAG',max_results=1)
        self.assertEqual(out[0]['url'],'https://example.org/article')
        self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['yahoo','startpage'])
    async def test_valid_primary_no_extra_search(self):
        text=Mock(return_value=[{'href':'https://example.org/a','title':'a'}])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'startpage,yahoo'}):
            sys.modules.pop('search',None)
            search=importlib.import_module('search')
            out=await search.search_web('RAG',max_results=1)
        self.assertEqual(len(out),1)
        self.assertEqual(text.call_count,1)
