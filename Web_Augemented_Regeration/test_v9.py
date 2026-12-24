"""Offline V9 tests. No live search or API calls."""
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch
from fusion import url_key, fuse_results, select_with_coverage
from planner import plan_initial_queries


def site(name, url=None):
    return {'title':name,'url':url or f'https://example.org/{name}','snippet':name}


def reply(obj):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(finish_reason='stop',
        message=types.SimpleNamespace(content=json.dumps(obj)))])


class FusionTests(unittest.TestCase):
    def test_rrf_formula(self):
        rows = fuse_results([('q1',[site('a'),site('b')]),('q2',[site('b'),site('a')]),('q3',[site('a')])])
        self.assertEqual(rows[0]['title'],'a')
        self.assertAlmostEqual(rows[0]['rrf_score'],2/61+1/62)
        self.assertEqual(rows[0]['query_ranks'],{'q1':1,'q2':2,'q3':1})

    def test_duplicate_query_and_url_only_count_once(self):
        rows = fuse_results([('q',[site('a'),site('a','https://example.org/a?utm_source=x#anchor')]),
                             (' Q ',[site('a')])])
        self.assertEqual(len(rows),1)
        self.assertAlmostEqual(rows[0]['rrf_score'],1/61)

    def test_query_parameters_preserved(self):
        self.assertNotEqual(url_key('https://example.org/a?id=1'),url_key('https://example.org/a?id=2'))
        self.assertEqual(url_key('HTTPS://EXAMPLE.ORG:443/a?id=1&utm_source=x#part'), 'https://example.org/a?id=1')

    def test_invalid_url_rejected(self):
        for url in ('file:///etc/passwd','https://user:pass@example.org','https://example.org:bad'):
            with self.assertRaises(ValueError):
                url_key(url)

    def test_specialized_source_retained(self):
        rows = fuse_results([('overview',[site('a'),site('b'),site('c')]),
                             ('pricing',[site('d')]),('privacy',[site('e')])])
        by = {r['title']:r for r in rows}
        ranked = [by[n] for n in 'abcde']
        result = select_with_coverage(ranked,['pricing','privacy'],3)
        self.assertEqual([r['title'] for r in result],['a','d','e'])

    def test_no_invented_coverage_candidates(self):
        ranked = fuse_results([('overview',[site('a')])])
        self.assertEqual(select_with_coverage(ranked,['missing'],5),ranked)
        self.assertEqual(select_with_coverage(ranked,['missing'],0),[])


class PlannerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.create=AsyncMock()
        fake=types.SimpleNamespace(MODEL='test',client=types.SimpleNamespace(chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self.create))))
        ctx=patch.dict(sys.modules,{'llm':fake})
        ctx.start(); self.addCleanup(ctx.stop)

    async def test_quick_no_extra_llm(self):
        plan=await plan_initial_queries('original','rewritten',2)
        self.assertEqual([p['query'] for p in plan],['original','rewritten'])
        self.create.assert_not_awaited()

    async def test_decomposition_validates_and_deduplicates(self):
        self.create.side_effect=[reply({'queries':[{'query':'original','objective':'duplicate'},
            {'query':'pricing A B','objective':'pricing'},{'query':'unrelated','objective':'unrelated'}]}),
            reply({'accepted_ids':[1,99,True]})]
        plan=await plan_initial_queries('original','rewritten',4)
        self.assertEqual([p['query'] for p in plan],['original','rewritten','pricing A B'])

    async def test_fallback_on_invalid_json(self):
        self.create.return_value=types.SimpleNamespace(choices=[types.SimpleNamespace(finish_reason='stop',
            message=types.SimpleNamespace(content='invalid'))])
        plan=await plan_initial_queries('original','rewritten',4)
        self.assertEqual([p['query'] for p in plan],['original','rewritten'])

    async def test_simple_question_avoids_validator(self):
        self.create.return_value=reply({'queries':[]})
        plan=await plan_initial_queries('original','original',5)
        self.assertEqual(len(plan),1)
        self.assertEqual(self.create.await_count,1)

    async def test_search_fuses_actual_rank_lists(self):
        # Import search with a mock DDGS, then replace search_web only.
        import importlib
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=object)}):
            sys.modules.pop('search',None)
            search=importlib.import_module('search')
            with patch.object(search,'search_web',AsyncMock(side_effect=[[site('a'),site('b')],[site('b')]])) as mock:
                result=await search.multi_query_search(['first',' First ','second'])
                self.assertEqual(mock.await_count,2)
                self.assertEqual(result[0]['title'],'b')
                self.assertEqual(result[0]['query_ranks'],{'first':2,'second':1})

    async def test_ranker_preserves_provenance_and_rejects_invalid_ids(self):
        import importlib
        sys.modules.pop('ranking',None)
        ranking=importlib.import_module('ranking')
        rows=fuse_results([('pricing',[site('a')]),('privacy',[site('b')])])
        self.create.return_value=reply({'rankings':[{'id':2,'score':91},{'id':1,'score':20},
            {'id':99,'score':100}]})
        result=await ranking.rank_websites('question',rows,top_k=2)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['query_ranks'],rows[1]['query_ranks'])

if __name__=='__main__':
    unittest.main()
