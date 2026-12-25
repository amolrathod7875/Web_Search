import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import token_budget as tb


def source(i, texts):
    return {'id':i,'title':f'Site {i}','url':f'https://example.com/{i}',
            'content':'\n\n---\n\n'.join(texts),'passages':[{'id':f'{i}:{j}', 'text':t,'rank_score':1/j} for j,t in enumerate(texts,1)]}


class RequestBudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'WEB_REQUEST_TOKEN_BUDGET':'7000','WEB_MAX_COMPLETION_TOKENS':'2400','WEB_RATE_LIMIT_RETRIES':'2','WEB_TOKEN_DEBUG':'0'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.est=patch('token_budget.input_estimate',return_value=5600)
        self.est.start();self.addCleanup(self.est.stop)
        self.api=AsyncMock(return_value='ok')
        self.kw={'model':'openai/gpt-oss-120b','messages':[{'role':'user','content':'query'}],'max_completion_tokens':4096}

    async def test_shrink_completion_preserving_input(self):
        self.assertEqual(await tb.budgeted_create(self.api,**self.kw),'ok')
        self.assertEqual(self.api.call_args.kwargs['max_completion_tokens'],1400)
        self.assertEqual(self.api.call_args.kwargs['messages'],self.kw['messages'])

    async def test_oversized_prompt_fails_before_request(self):
        with patch('token_budget.input_estimate',return_value=6800):
            with self.assertRaises(tb.TokenBudgetError): await tb.budgeted_create(self.api,**self.kw)
        self.api.assert_not_awaited()

    async def test_retry_after(self):
        class RateLimit(Exception):
            status_code=429
            response=SimpleNamespace(headers={'retry-after':'0.5'})
        self.api.side_effect=[RateLimit(),'ok']
        with patch('token_budget.asyncio.sleep',AsyncMock()) as sleep:
            self.assertEqual(await tb.budgeted_create(self.api,**self.kw),'ok')
            sleep.assert_awaited_once_with(.6)
        self.assertEqual(self.api.await_count,2)

    async def test_413_not_retried(self):
        class TooLarge(Exception): status_code=413
        self.api.side_effect=TooLarge()
        with self.assertRaises(TooLarge): await tb.budgeted_create(self.api,**self.kw)
        self.assertEqual(self.api.await_count,1)

    async def test_large_audit_output_capped(self):
        with patch('token_budget.input_estimate',return_value=1000):
            await tb.budgeted_create(self.api,**{**self.kw,'max_completion_tokens':8192})
        self.assertEqual(self.api.call_args.kwargs['max_completion_tokens'],2400)

    async def test_stream_flag_preserved(self):
        await tb.budgeted_create(self.api,**self.kw,stream=True)
        self.assertTrue(self.api.call_args.kwargs['stream'])


class EvidenceBudgetTests(unittest.TestCase):
    def setUp(self):
        self.counter=patch('token_budget.count',side_effect=lambda t:len(t))
        self.counter.start();self.addCleanup(self.counter.stop)
        self.a=source(1,['First exact evidence.','Long evidence '*300])
        self.b=source(2,['Second exact evidence.'])

    def test_budget_and_ids(self):
        out=tb.budget_evidence([self.a,self.b],limit=1000)
        self.assertLessEqual(tb.evidence_cost(out),1000)
        self.assertEqual([p['id'] for s in out for p in s['passages']],['1:1','2:1'])
        self.assertEqual(out[0]['content'],'First exact evidence.')
        self.assertEqual(len(self.a['passages']),2)

    def test_pins_retained(self):
        out=tb.budget_evidence([self.a,self.b],pins=['2:1'],limit=1000)
        self.assertIn('2:1',[p['id'] for s in out for p in s['passages']])

    def test_large_pin_fails_closed(self):
        with self.assertRaises(tb.TokenBudgetError): tb.budget_evidence([self.a,self.b],pins=['1:2'],limit=1000)

    def test_no_complete_passage_fails_closed(self):
        with self.assertRaises(tb.TokenBudgetError): tb.budget_evidence([source(1,['Long '*1000])],limit=400)


if __name__=='__main__': unittest.main()
