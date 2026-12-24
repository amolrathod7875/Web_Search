"""Offline selection tests. No model downloads, API keys, or browser."""
import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch
from evidence import select_evidence, split_passages, distinct_queries
from reranker import validate_scores, score_pairs, _load_model


def source(i, content):
    return {'id': i, 'title': f'Source {i}', 'url': f'https://example.org/{i}', 'content': content}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ, {'WEB_RERANKER':'off'})
        env.start(); self.addCleanup(env.stop)

    def test_late_passage(self):
        result=select_evidence('battery','battery',[source(4,'unrelated '*2000+'battery capacity 4000 mAh')],top_k=1)
        self.assertIn('4000 mAh',result[0]['content'])
        self.assertEqual(result[0]['id'],4)

    def test_no_lexical_overlap_semantic_rescue(self):
        result=select_evidence('productivity','productivity',[source(7,'Automation reduces repetitive manual workloads.')],
                               scorer=lambda pairs:[.95]*len(pairs))
        self.assertEqual(result[0]['id'],7)
        self.assertEqual(result[0]['evidence_backend'],'custom')

    def test_semantic_ranking_disambiguates_keyword_matches(self):
        sources=[source(1,'Python snake habitat and diet.'),source(2,'Python programming language supports functions.')]
        result=select_evidence('Python','Python',sources,top_k=1,
                               scorer=lambda pairs:[.99 if 'programming' in p else .01 for q,p in pairs])
        self.assertEqual(result[0]['id'],2)

    def test_semantic_only_can_outrank_keyword_distractor(self):
        rows=[source(1,'Productivity software advertising.'),source(2,'Automation reduces manual workloads.')]
        result=select_evidence('productivity','productivity',rows,top_k=1,
                               scorer=lambda pairs:[.99 if 'Automation' in p else .01 for q,p in pairs])
        self.assertEqual(result[0]['id'],2)

    def test_facet_coverage(self):
        rows=[source(1,'Product pricing costs 20 dollars.'),source(2,'Product privacy retention policy.'),source(3,'Product coding capabilities.')]
        result=select_evidence('product','product',rows,top_k=3,research_queries=['pricing','privacy','coding'])
        self.assertEqual({s['id'] for s in result},{1,2,3})

    def test_fallback_on_failure(self):
        def bad(pairs): raise RuntimeError('simulated failure')
        rows=[source(1,'Python programming language.')]
        self.assertEqual(select_evidence('Python','Python',rows,scorer=bad)[0]['evidence_backend'],'bm25')

    def test_fallback_on_invalid_scores(self):
        rows=[source(1,'Python programming language.')]
        self.assertEqual(select_evidence('Python','Python',rows,scorer=lambda pairs:[float('nan')])[0]['evidence_backend'],'bm25')

    def test_dedup_and_conflicting_numbers(self):
        rows=[source(1,'Price is 20 dollars.'),source(2,'Price is 20 dollars.'),source(3,'Price is 30 dollars.')]
        result=select_evidence('price','price',rows)
        self.assertEqual(len(result),2)
        self.assertTrue(any('30 dollars' in s['content'] for s in result))

    def test_source_cap_and_passage_ids(self):
        rows=[source(9,' '.join(f'battery cell{i}' for i in range(600)))]
        result=select_evidence('battery','battery',rows,top_k=10,max_per_source=2)
        self.assertEqual(result[0]['passage_count'],2)
        self.assertTrue(all(p['id'].startswith('9:') for p in result[0]['passages']))

    def test_budget_and_query_dedup(self):
        rows=[source(i,' '.join(f'battery cell{i}_{j}' for j in range(300))) for i in range(1,16)]
        seen=[]
        def mock(pairs): seen.extend(pairs);return [.9]*len(pairs)
        queries=['battery',' BATTERY ']+[f'cell {i}' for i in range(15)]
        result=select_evidence('battery','battery',rows,top_k=15,research_queries=queries,scorer=mock)
        self.assertLessEqual(len(seen),480)
        self.assertLessEqual(sum(s['passage_count'] for s in result),15)
        self.assertEqual(len(distinct_queries('battery','battery',queries)),10)

    def test_passage_boundaries_and_invalid_config(self):
        text='\n'.join(f'word{i}' for i in range(380))
        chunks=split_passages(text)
        self.assertTrue(all(len(c.split())<=160 for c in chunks))
        self.assertIn('word379',chunks[-1])
        self.assertIn('\n',chunks[0])
        with self.assertRaises(ValueError): split_passages(text,10,10)

    def test_empty_and_no_relevance(self):
        self.assertEqual(select_evidence('battery','battery',[]),[])
        self.assertEqual(select_evidence('battery','battery',[source(1,'plant flowers')]),[])

    def test_score_validation(self):
        self.assertEqual(validate_scores(.5,1),[.5])
        for scores in ([.1,.2], [float('inf')], [-1], [1.1]):
            with self.assertRaises(ValueError): validate_scores(scores,1)

    def test_model_adapter_mock(self):
        from unittest.mock import Mock
        model=Mock();model.compute_score.return_value=[.8,.3]
        cls=Mock(return_value=model)
        _load_model.cache_clear()
        self.addCleanup(_load_model.cache_clear)
        with patch.dict(sys.modules,{'FlagEmbedding':types.SimpleNamespace(FlagReranker=cls)}), patch.dict(os.environ,{'WEB_RERANKER_DEVICE':'cpu','WEB_RERANKER_MODEL':'test'}):
            self.assertEqual(score_pairs([('q','a'),('q','b')]),[.8,.3])
            self.assertEqual(score_pairs([('q','a'),('q','b')]),[.8,.3])
        cls.assert_called_once_with('test',devices=['cpu'],use_fp16=False)
        self.assertTrue(model.compute_score.call_args.kwargs['normalize'])

    def test_raw_markdown_preferred(self):
        mocks={'crawl4ai':types.SimpleNamespace(AsyncWebCrawler=object,CrawlerRunConfig=object),
               'crawl4ai.async_dispatcher':types.SimpleNamespace(MemoryAdaptiveDispatcher=object,RateLimiter=object),
               'crawl4ai.markdown_generation_strategy':types.SimpleNamespace(DefaultMarkdownGenerator=object)}
        with patch.dict(sys.modules,mocks):
            spec=importlib.util.spec_from_file_location('crawl_v10_test',os.path.join(os.path.dirname(__file__),'crawl.py'))
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self.assertEqual(module.extract_content(types.SimpleNamespace(raw_markdown='full text',fit_markdown='filtered')),'full text')
            self.assertEqual(module.extract_content(types.SimpleNamespace(raw_markdown='',fit_markdown='filtered')),'filtered')
            self.assertEqual(module.extract_content(None),'')

if __name__=='__main__': unittest.main()
