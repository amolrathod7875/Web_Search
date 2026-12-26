"""Offline tests: live network, provider and inference deliberately mocked."""
import importlib
import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch

PAGE={'id':1,'title':'Database systems','url':'https://example.org/db','content':'Database management systems reduce redundancy through shared storage and controlled access. Transactions provide atomicity and consistent updates. Security mechanisms restrict access to authorized users. Database constraints enforce data integrity and valid references.'}
EVIDENCE=[{**PAGE,'passages':[{'id':'1:1','text':PAGE['content']}]}]
PLAN={'query':'Compare DBMS and files','mode':'smart','objectives':['data redundancy','data integrity'],'queries':['database management system advantages file system'],'clarification':''}
DRAFT={'units':[{'text':'Database constraints enforce data integrity.','refs':['1:1']}],'missing':[]}
REVIEW={'units':[{'id':1,'ok':True,'quotes':[{'id':'1:1','quote':'Database constraints enforce data integrity and valid references.'}],'reason':''}],'complete':True,'missing':[]}

class AdaptiveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        modules={'llm':types.SimpleNamespace(client=None,MODEL='openai/gpt-oss-120b',completed_text=lambda x:x),
                 'search':types.SimpleNamespace(multi_query_search=AsyncMock()),
                 'crawl':types.SimpleNamespace(crawl_web=AsyncMock()),
                 'citations':types.SimpleNamespace(extract_citations=lambda x:[])}
        self.stack=patch.dict(sys.modules,modules); self.stack.start(); self.addCleanup(self.stack.stop)
        for name in ('adaptive','adaptive_evidence','claims'): sys.modules.pop(name,None)
        self.a=importlib.import_module('adaptive'); self.e=importlib.import_module('adaptive_evidence')
        self.env=patch.dict(os.environ,{'WEB_V16_RERANK':'adaptive','WEB_RERANKER':'bge','WEB_V16_EVIDENCE_TOKENS':'1400'}); self.env.start(); self.addCleanup(self.env.stop)
        self.addCleanup(lambda: [sys.modules.pop(n,None) for n in ('adaptive','adaptive_evidence')])
    def test_query_dedup(self):
        self.assertEqual(self.a.unique_queries(['DBMS (advantages)','DBMS advantages','DBMS security'],3),['DBMS (advantages)','DBMS security'])
    async def test_single_planner(self):
        with patch.object(self.a,'ask',AsyncMock(return_value=PLAN)) as ask:
            p=await self.a.plan_request('DBMS advantages',mode='quick')
        self.assertEqual(ask.await_count,1); self.assertEqual(p['mode'],'quick')
    def test_compact_budget(self):
        with patch.object(self.e,'count',side_effect=len):
            ev,b=self.e.select_compact('DBMS database integrity',['security','transactions'],[PAGE],'smart')
            self.assertTrue(ev); self.assertEqual(b,'bm25'); self.assertLessEqual(len(self.e.packed(self.e.evidence_view(ev))),1400)
        self.assertTrue(all(p['text'] in PAGE['content'] for s in ev for p in s['passages']))
    def test_smart_skips_bge(self):
        with patch.object(self.e,'score_pairs',Mock(side_effect=AssertionError)) as score:
            self.e.select_compact('database constraints',[],[PAGE],'smart'); score.assert_not_called()
    def test_deep_caps_bge(self):
        page={**PAGE,'content':(PAGE['content']+'\n\n')*50}
        with patch.object(self.e,'score_pairs',side_effect=lambda pairs:[.8]*len(pairs)) as score:
            self.e.select_compact('database constraints',[],[page],'deep')
            self.assertLessEqual(len(score.call_args.args[0]),12)
    def test_deterministic_citations(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        accepted,complete,_=self.a.validate_review(REVIEW,units,EVIDENCE)
        self.assertTrue(complete); self.assertEqual(self.a.render(accepted,EVIDENCE),'Database constraints enforce data integrity. [1]')
    def test_invented_quote_rejected(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        bad={**REVIEW,'units':[{'id':1,'ok':True,'quotes':[{'id':'1:1','quote':'invented evidence not in source'}]}]}
        accepted,complete,_=self.a.validate_review(bad,units,EVIDENCE)
        self.assertFalse(accepted); self.assertFalse(complete)
    def test_invalid_source_rejected(self):
        with self.assertRaises(ValueError): self.a.validate_draft({'units':[{'text':'test','refs':['9:9']}]},EVIDENCE)
    def test_unsupported_number_rejected(self):
        units,_=self.a.validate_draft({'units':[{'text':'Database constraints prevent 99% of errors.','refs':['1:1']}]},EVIDENCE)
        self.assertFalse(self.a.validate_review(REVIEW,units,EVIDENCE)[0])
    def test_omitted_audit_unit_fails(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        with self.assertRaises(ValueError): self.a.validate_review({'units':[],'complete':True,'missing':[]},units,EVIDENCE)
    def mocks(self, replies, evidence=None):
        self.a.ask=AsyncMock(side_effect=replies)
        self.a.multi_query_search=AsyncMock(return_value=[{'url':PAGE['url'],'title':PAGE['title']}])
        self.a.crawl_web=AsyncMock(return_value=[PAGE])
        self.a.select_compact=Mock(side_effect=evidence or [(EVIDENCE,'bm25')])
    async def test_three_calls_end_to_end(self):
        self.mocks([PLAN,DRAFT,REVIEW]); out=await self.a.run_agent('DBMS advantages')
        self.assertTrue(out['verified']); self.assertEqual(out['logical_llm_calls'],3); self.assertEqual(out['rounds'],1); self.assertIn('[1]',out['answer'])
    async def test_no_web_no_generation(self):
        self.mocks([PLAN],evidence=[([], 'bm25'),([], 'bm25')]); self.a.multi_query_search.return_value=[]
        out=await self.a.run_agent('DBMS advantages'); self.assertFalse(out['verified']); self.assertEqual(self.a.ask.await_count,1)
    async def test_partial_retained_on_later_error(self):
        partial={**REVIEW,'complete':False,'missing':['security']}
        ev2=[{**PAGE,'passages':[{'id':'1:2','text':'Security mechanisms restrict access to authorized users.'}]}]
        self.mocks([PLAN,DRAFT,partial,RuntimeError('simulated error')],evidence=[(EVIDENCE,'bm25'),(ev2,'bm25')]); out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertTrue(out['verified']); self.assertIn('security',out['issues']); self.a.crawl_web.assert_awaited_once()
    async def test_local_recovery_before_new_search(self):
        partial={**REVIEW,'complete':False,'missing':['security']}
        ev2=[{**PAGE,'passages':[{'id':'1:2','text':'Security mechanisms restrict access to authorized users.'}]}]
        draft2={'units':[{'text':'Security mechanisms restrict access to authorized users.','refs':['1:2']}],'missing':[]}
        review2={'units':[{'id':1,'ok':True,'quotes':[{'id':'1:2','quote':'Security mechanisms restrict access to authorized users.'}]}],'complete':True,'missing':[]}
        self.mocks([PLAN,DRAFT,partial,draft2,review2],evidence=[(EVIDENCE,'bm25'),(ev2,'bm25')]); out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PASS'); self.assertEqual(out['logical_llm_calls'],5); self.a.multi_query_search.assert_awaited_once(); self.a.crawl_web.assert_awaited_once()
    async def test_auto_quick_repairs_same_evidence_once(self):
        plan={**PLAN,'mode':'quick'}
        partial={**REVIEW,'complete':False,'missing':['security']}
        self.mocks([plan,DRAFT,partial,DRAFT,REVIEW],evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25')])
        result=await self.a.run_agent('DBMS advantages',mode='auto')
        self.assertEqual(result['verdict'],'PASS')
        self.assertEqual(result['logical_llm_calls'],5)
        self.a.multi_query_search.assert_awaited_once()
        self.a.crawl_web.assert_awaited_once()
        self.assertTrue(self.a.ask.call_args_list[3].args[1]['previously_supported_points'])
    async def test_explicit_quick_keeps_three_calls(self):
        plan={**PLAN,'mode':'quick'}
        partial={**REVIEW,'complete':False,'missing':['security']}
        self.mocks([plan,DRAFT,partial]); result=await self.a.run_agent('DBMS advantages',mode='quick')
        self.assertEqual(result['verdict'],'PARTIAL'); self.assertEqual(result['logical_llm_calls'],3)
    async def test_optional_draft_gap_not_material(self):
        self.mocks([PLAN,{**DRAFT,'missing':['optional example']},REVIEW]); result=await self.a.run_agent('DBMS advantages')
        self.assertEqual(result['verdict'],'PASS'); self.assertEqual(result['issues'],[])
    def test_rejected_quote_names_claim_for_recovery(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        bad={**REVIEW,'units':[{'id':1,'ok':True,'quotes':[{'id':'1:1','quote':'invented quote'}]}]}
        accepted,complete,gaps=self.a.validate_review(bad,units,EVIDENCE)
        self.assertFalse(complete); self.assertFalse(accepted); self.assertIn(units[0]['text'],gaps[0])
    def test_evidence_diverse_facets(self):
        texts=['Security mechanisms restrict access to authorized users and protect sensitive database records.', 'Transactions provide atomicity and consistent updates for multiple concurrent database operations.', 'Database constraints enforce data integrity and valid references for persistent records.']
        pages=[{**PAGE,'id':i,'url':f'https://example.org/{i}','content':text} for i,text in enumerate(texts,1)]
        with patch.object(self.e,'count',side_effect=len):
            ev,_=self.e.select_compact('DBMS advantages',['security','transactions','integrity'],pages,'smart')
        self.assertEqual({s['id'] for s in ev},{1,2,3})

    async def test_quota_exhaustion_no_search(self):
        with patch.object(self.a,'daily_quota_message',return_value='daily quota exhausted'):
            out=await self.a.run_agent('DBMS advantages')
        self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],0); self.a.multi_query_search.assert_not_awaited()

if __name__=='__main__': unittest.main()
