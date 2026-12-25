"""Offline V7.1 regression tests. Run beside the project's actual citations.py."""
import importlib
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch


def response(content):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(
        finish_reason='stop', message=types.SimpleNamespace(content=content))])


def source(i):
    return {'id': i, 'title': f'Site {i}', 'url': f'https://example.com/{i}',
            'content': f'Unique evidence {i}.'}


class AccuracyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.create = AsyncMock()
        client = types.SimpleNamespace(chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self.create)))
        self.search = AsyncMock()
        self.crawl = AsyncMock()
        self.modules = patch.dict(sys.modules, {
            'groq': types.SimpleNamespace(AsyncGroq=lambda **kw: client),
            'dotenv': types.SimpleNamespace(load_dotenv=lambda: None),
            'query': types.SimpleNamespace(rewrite_query=AsyncMock(side_effect=lambda q: q)),
            'search': types.SimpleNamespace(multi_query_search=self.search),
            'ranking': types.SimpleNamespace(rank_websites=AsyncMock(side_effect=lambda query, results, top_k: results)),
            'crawl': types.SimpleNamespace(crawl_web=self.crawl),
            'evidence': types.SimpleNamespace(select_evidence=lambda **kw: kw['sources']),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        for name in ('llm', 'claims', 'verification', 'agent'):
            sys.modules.pop(name, None)
        self.llm = importlib.import_module('llm')
        self.verify = importlib.import_module('verification')
        self.agent = importlib.import_module('agent')
        self.agent.plan_objectives = AsyncMock(return_value=[{'id':1,'objective':'Question','scope':'whole_question'}])
        self.agent.audit_coverage = AsyncMock(return_value={'valid':True,'complete':True,'meaningful':True,'objectives':[], 'error':None})
        self.sources = [source(i) for i in range(1, 6)]

    def test_all_sources_and_empty(self):
        context = self.llm.build_context(self.sources)
        for s in self.sources:
            self.assertIn(f"SOURCE [{s['id']}]", context)
            self.assertIn(s['content'], context)
        self.assertEqual(self.llm.build_context([]), '')

    async def test_generation_has_all_evidence(self):
        self.create.return_value = response('Claim [1][5]')
        await self.llm.generate_answer('Question', self.sources)
        payload = self.create.call_args.kwargs['messages'][1]['content']
        self.assertIn('Unique evidence 5.', payload)

    async def test_verifier_has_all_evidence(self):
        self.create.side_effect = [response(json.dumps({'verdict': 'PASS', 'issues': []})),
            response(json.dumps({'units':[{'id':1,'kind':'factual','claims':[{'answer_excerpt':'Claim',
                'status':'SUPPORTED','reason':'Mocked support','evidence':[{'passage_id':'5:1','quote':'Unique evidence 5.'}]}]}]}))]
        result = await self.verify.verify_answer('Question', 'Claim [5]', self.sources)
        self.assertEqual(result['verdict'], 'PASS')
        payload = json.loads(self.create.call_args_list[0].kwargs['messages'][1]['content'])
        self.assertIn('Unique evidence 5.', payload['evidence'])

    async def test_invalid_citation_rejected_without_llm(self):
        result = await self.verify.verify_answer('Question', 'Claim [99]', self.sources)
        self.assertEqual(result['verdict'], 'REVISE')
        self.create.assert_not_awaited()

    async def test_partial_cannot_pass_during_research(self):
        self.create.return_value = response(json.dumps({'verdict': 'PARTIAL', 'issues': ['Missing price']}))
        result = await self.verify.verify_answer('Question', 'Claim [1]', self.sources)
        self.assertEqual(result['verdict'], 'INSUFFICIENT')

    async def test_verified_partial_after_budget(self):
        self.create.side_effect = [response('Known fact [1]. Price could not be verified.'),
            response(json.dumps({'verdict': 'PARTIAL', 'issues': ['Missing price']})),
            response(json.dumps({'units':[{'id':1,'kind':'factual','claims':[{'answer_excerpt':'Known fact',
                'status':'SUPPORTED','reason':'Mocked support','evidence':[{'passage_id':'1:1','quote':'Unique evidence 1.'}]}]}]}))]
        result = await self.verify.verify_partial('Question', 'Draft [1]', self.sources, ['Missing price'])
        self.assertTrue(result['verified'])
        self.assertEqual(result['verdict'], 'PARTIAL')
        self.assertTrue(result['answer'].startswith('Partial answer'))

    async def test_failed_partial_not_published(self):
        self.create.side_effect = [response('Unsupported [99]')]
        result = await self.verify.verify_partial('Question', 'Draft [1]', self.sources, ['Missing price'])
        self.assertFalse(result['verified'])
        self.assertEqual(result['answer'], '')

    async def test_agent_researches_before_partial(self):
        self.search.side_effect = [[source(1)], [source(2)]]
        self.crawl.side_effect = [[source(1)], [source(2)]]
        self.agent.generate_answer = AsyncMock(return_value='Draft [1]')
        self.agent.verify_and_repair = AsyncMock(side_effect=[
            {'verified': False, 'verdict': 'INSUFFICIENT', 'issues': ['Missing price']},
            {'verified': True, 'verdict': 'PASS', 'issues': [], 'answer': 'Complete [1][2]'},
        ])
        self.agent.plan_followup = AsyncMock(return_value=['price'])
        self.agent.verify_partial = AsyncMock()
        result = await self.agent.run_agent('Question', max_rounds=2)
        self.assertEqual(result['rounds'], 2)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual([s['id'] for s in result['evidence']], [1, 2])
        self.agent.verify_partial.assert_not_awaited()

    async def test_agent_partial_only_after_last_round(self):
        self.search.return_value = [source(1)]
        self.crawl.return_value = [source(1)]
        self.agent.generate_answer = AsyncMock(return_value='Draft [1]')
        self.agent.verify_and_repair = AsyncMock(return_value={'verified': False,
            'verdict': 'INSUFFICIENT', 'issues': ['Missing price']})
        self.agent.verify_partial = AsyncMock(return_value={'verified': True, 'verdict': 'PARTIAL',
            'issues': ['Missing price'], 'answer': 'Partial answer [1]'})
        result = await self.agent.run_agent('Question', max_rounds=1)
        self.assertEqual(result['verdict'], 'PARTIAL')
        self.agent.verify_partial.assert_awaited_once()

    async def test_agent_no_partial_on_verifier_error(self):
        self.search.return_value = [source(1)]
        self.crawl.return_value = [source(1)]
        self.agent.generate_answer = AsyncMock(return_value='Draft [1]')
        self.agent.verify_and_repair = AsyncMock(return_value={'verified': False,
            'verdict': 'ERROR', 'issues': ['API failure']})
        self.agent.verify_partial = AsyncMock()
        result = await self.agent.run_agent('Question', max_rounds=3)
        self.assertFalse(result['verified'])
        self.agent.verify_partial.assert_not_awaited()

if __name__ == '__main__':
    unittest.main()
