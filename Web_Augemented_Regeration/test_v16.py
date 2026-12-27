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
        modules={'llm':types.SimpleNamespace(client=None,groq_client_for=lambda task:None,MODEL='openai/gpt-oss-120b',completed_text=lambda x:x),
                 'search':types.SimpleNamespace(multi_query_search=AsyncMock()),
                 'crawl':types.SimpleNamespace(crawl_web=AsyncMock()),
                 'citations':types.SimpleNamespace(extract_citations=lambda x:[])}
        self.stack=patch.dict(sys.modules,modules); self.stack.start(); self.addCleanup(self.stack.stop)
        for name in ('adaptive','adaptive_evidence','claims'): sys.modules.pop(name,None)
        self.a=importlib.import_module('adaptive'); self.e=importlib.import_module('adaptive_evidence')
        self.env=patch.dict(os.environ,{'WEB_V16_RERANK':'adaptive','WEB_RERANKER':'bge','WEB_V16_EVIDENCE_TOKENS':'1400'}); self.env.start(); self.addCleanup(self.env.stop)
        os.environ.pop('WEB_MAX_LOGICAL_LLM_CALLS',None)
        self.addCleanup(lambda: [sys.modules.pop(n,None) for n in ('adaptive','adaptive_evidence')])
    def test_ledger_provenance_and_literal_support(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        reviewed,*_=self.a.validate_review(REVIEW,units,EVIDENCE)
        ledger=self.a.ClaimLedger(); ledger.accept(reviewed,EVIDENCE,REVIEW)
        support=next(iter(ledger.entries.values()))['support'][0]
        self.assertEqual(support['url'],PAGE['url'])
        self.assertEqual(support['supporting_spans'],[REVIEW['units'][0]['quotes'][0]['quote']])
        different=[{**EVIDENCE[0],'url':'https://example.org/other'}]
        self.assertFalse(self.a.same_or_subset_evidence(EVIDENCE,different))
        self.assertFalse(self.a.carry_reviewed(units,EVIDENCE,different,[]))

    def test_ledger_reserves_old_claims_against_full_replacement(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        fresh=[{'id':i,'text':f'New assertion {i}.','refs':['1:1']} for i in range(1,9)]
        combined=self.a.carry_reviewed(units,EVIDENCE,EVIDENCE,fresh)
        self.assertEqual(len(combined),8)
        self.assertEqual(combined[0]['text'],units[0]['text'])
        self.assertEqual([u['id'] for u in combined],list(range(1,9)))

    def test_ledger_sticky_rejection_and_corrected_assertion(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        ledger=self.a.ClaimLedger(); ledger.accept(units,EVIDENCE)
        ledger.observe_rejections({'units':[{'id':1,'ok':False,'reason':'Contradicted by evidence'}]},units)
        ledger.accept(units,EVIDENCE)
        self.assertFalse(ledger.eligible(units))
        self.assertEqual(ledger.summary()[0]['state'],'rejected')
        corrected=[{**units[0],'text':'Database constraints enforce valid references.'}]
        ledger.register(corrected)
        self.assertNotEqual(ledger.summary()[0]['claim_id'],ledger.summary()[1]['claim_id'])
        self.assertEqual(ledger.summary()[1]['state'],'unreviewed')

    def test_ledger_explicit_conflict_vetoes_positive(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        ledger=self.a.ClaimLedger()
        ledger.observe_rejections({**REVIEW,'conflicting_reviewed_ids':[1]},units)
        ledger.accept(units,EVIDENCE)
        self.assertFalse(ledger.eligible(units))
        self.assertEqual(ledger.summary()[0]['state'],'contradicted')

    async def test_ledger_all_bad_positive_references_with_gaps_retains_earlier_claim(self):
        partial={**REVIEW,'complete':False,'missing':['mechanism']}
        failed={'units':[{'id':1,'ok':True,'support':[['9:9',[1]]]},{'id':2,'ok':False,'reason':'redundant with unit 1'}], 'complete':False,'missing':['definition']}
        draft2={'units':[DRAFT['units'][0],{'text':'Database constraints enforce valid references.','refs':['1:1']}],'missing':[]}
        self.mocks([PLAN,DRAFT,partial,draft2,failed],evidence=[(EVIDENCE,'bm25')]*2)
        out=await self.a.run_agent('Explain me DBMS',mode='smart')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertIn('Database constraints enforce data integrity.',out['answer'])
        self.assertIn('valid support references',out['recovery_error'])
        self.assertNotIn('Database constraints enforce valid references.',out['answer'])
        self.assertEqual(out['claim_ledger'][0]['state'],'supported')

    async def test_ledger_retains_prior_only_on_unchanged_evidence(self):
        draft={'units':[DRAFT['units'][0],{'text':'Security mechanisms restrict access to authorized users.','refs':['1:1']}],'missing':[]}
        first={**REVIEW,'complete':False,'missing':['mechanism'],'units':[REVIEW['units'][0],{'id':2,'ok':False,'reason':'redundant with unit 1'}]}
        later={'units':[{'id':1,'ok':True,'support':[['9:9',[1]]]},{'id':2,'ok':True,'support':[['1:1',[3]]]}],'complete':False,'missing':['mechanism']}
        self.mocks([PLAN,draft,first,draft,later],evidence=[(EVIDENCE,'bm25')]*2)
        out=await self.a.run_agent('Explain me DBMS',mode='smart')
        self.assertEqual(out['verdict'],'PARTIAL')
        self.assertIn('Database constraints enforce data integrity.',out['answer'])
        self.assertIn('Security mechanisms',out['answer'])
        self.assertTrue(any('earlier review on unchanged evidence' in x for x in out['issues']))

    async def test_ledger_malformed_later_audit_never_restores_explicitly_rejected_claim(self):
        draft,initial,_=self.targeted_fixture()
        initial={'units':[{'id':1,'ok':True,'support':[['1:1',[4]]]},{'id':2,'ok':True,'support':[['1:1',[3]]]},{'id':3,'ok':True,'support':[['1:1',[2]]]}],'complete':False,'missing':['gap']}
        bad={'units':[{'id':1,'ok':False,'reason':'Contradicted by evidence'},None],'complete':False,'missing':['definition']}
        self.mocks([PLAN,draft,initial,draft,bad],evidence=[(EVIDENCE,'bm25')]*2)
        out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertNotIn('Database constraints',out['answer'])
        self.assertIn('Security mechanisms',out['answer'])
        self.assertIn('AuditSchemaError',out['recovery_error'])
        self.assertEqual(out['claim_ledger'][0]['state'],'rejected')

    async def test_invalid_positive_reference_targeted_repair(self):
        draft,initial,repair=self.targeted_fixture()
        initial['units'].append({'id':1,'ok':True,'support':[['9:9',[1]]]})
        self.mocks([PLAN,draft,initial,repair])
        out=await self.a.run_agent('Explain me DBMS',mode='smart')
        payload=self.a.ask.call_args_list[3].args[1]
        self.assertTrue(payload['targeted_repair']); self.assertEqual([u['id'] for u in payload['units']],[1])
        self.assertIn('Database constraints',out['answer'])
        self.assertEqual(out['logical_llm_calls'],4)
        self.assertEqual(out['verdict'],'PARTIAL') # three units, below Smart depth floor

    def test_positive_repair_cannot_replace_negative_row(self):
        draft,initial,repair=self.targeted_fixture()
        units,_=self.a.validate_draft(draft,EVIDENCE)
        initial['units'].append({'id':1,'ok':False,'reason':'Unsupported definition'})
        accepted,*_=self.a.review_available_units(initial,units,EVIDENCE)
        with self.assertRaises(ValueError):
            self.a.merge_targeted_review(initial,repair,units,EVIDENCE,accepted,retry_positive={1})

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
        with patch.dict(os.environ,{'WEB_RERANKER_DEVICE':'cuda'}), patch.object(self.e,'score_pairs',side_effect=lambda pairs:[.8]*len(pairs)) as score:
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
    def test_incomplete_audit_retains_only_supported_rows(self):
        draft={'units':[DRAFT['units'][0],{'text':'Security mechanisms restrict access to authorized users.','refs':['1:1']}],'missing':[]}
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,complete,gaps,omitted=self.a.review_available_units(REVIEW,units,EVIDENCE)
        self.assertEqual([u['id'] for u in accepted],[1]); self.assertFalse(complete); self.assertTrue(omitted)
        self.assertIn('Audit omitted unit 2; not verified.',gaps)
    def test_incomplete_audit_never_accepts_invalid_support(self):
        units,_=self.a.validate_draft({'units':[DRAFT['units'][0],{'text':'Security mechanisms restrict access to authorized users.','refs':['1:1']}]},EVIDENCE)
        bad={**REVIEW,'units':[{'id':1,'ok':True,'support':[['9:9',[1]]]}]}
        with self.assertRaisesRegex(ValueError,'Audit omitted units'):
            self.a.review_available_units(bad,units,EVIDENCE)
    def test_incomplete_audit_duplicate_id_not_salvaged(self):
        units,_=self.a.validate_draft({'units':[DRAFT['units'][0],{'text':'Security mechanisms restrict access to authorized users.','refs':['1:1']}]},EVIDENCE)
        bad={**REVIEW,'units':REVIEW['units']*2}
        with self.assertRaisesRegex(ValueError,'Malformed audit unit'):
            self.a.review_available_units(bad,units,EVIDENCE)
    async def test_quick_incomplete_audit_returns_partial_without_research(self):
        draft={'units':[DRAFT['units'][0],{'text':'Security mechanisms restrict access to authorized users.','refs':['1:1']}],'missing':[]}
        self.mocks([{**PLAN,'mode':'quick'},draft,REVIEW])
        out=await self.a.run_agent('DBMS advantages',mode='quick')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertTrue(out['verified']); self.assertEqual(out['logical_llm_calls'],3)
        self.assertIn('not reviewed',out['answer']); self.assertIn('Database constraints',out['answer']); self.assertNotIn('Security mechanisms',out['answer'])
        self.a.multi_query_search.assert_awaited_once()
    def targeted_fixture(self):
        texts=[('Database constraints enforce data integrity and valid references.','definition',4),
               ('Security mechanisms restrict access to authorized users.','mechanism',3),
               ('Transactions provide atomicity and consistent updates.','benefits',2)]
        draft={'units':[{'text':t,'refs':['1:1'],'section':section} for t,section,_ in texts],'missing':[]}
        initial={'units':[{'id':3,'ok':True,'support':[['1:1',[2]]]},{'id':2,'ok':True,'support':[['1:1',[3]]]}],
                 'complete':False,'missing':['definition']}
        repair={'units':[{'id':1,'ok':True,'support':[['1:1',[4]]]}],'complete':True,'missing':[], 'conflicting_reviewed_ids':[]}
        return draft,initial,repair

    async def test_targeted_omission_repair_uses_same_evidence_and_original_ids(self):
        draft,initial,repair=self.targeted_fixture()
        self.mocks([PLAN,draft,initial,repair])
        out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertEqual(out['verdict'],'PASS'); self.assertEqual(out['logical_llm_calls'],4)
        self.assertEqual(out['answer'].count('[1]'),3)
        self.a.multi_query_search.assert_awaited_once(); self.a.crawl_web.assert_awaited_once()
        self.a.select_compact.assert_called_once()
        first=self.a.ask.call_args_list[2].args[1]; targeted=self.a.ask.call_args_list[3].args[1]
        self.assertTrue(targeted['targeted_repair']); self.assertEqual(targeted['required_unit_ids'],[1])
        self.assertEqual(targeted['evidence'],first['evidence'])
        self.assertEqual([u['id'] for u in targeted['units']],[1])
        self.assertEqual({u['id'] for u in targeted['reviewed_units']},{2,3})
        self.assertLess(out['answer'].index('Database constraints'),out['answer'].index('Security mechanisms'))
        self.assertLess(out['answer'].index('Security mechanisms'),out['answer'].index('Transactions'))

    async def test_targeted_failure_preserves_only_reviewed_rows(self):
        draft,initial,repair=self.targeted_fixture()
        class RateLimitError(RuntimeError): status_code=429
        self.mocks([PLAN,draft,initial,RateLimitError('quota')])
        out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],4)
        self.assertNotIn('Database constraints',out['answer']); self.assertIn('Security mechanisms',out['answer'])
        self.assertIn('429',out['recovery_error']); self.a.multi_query_search.assert_awaited_once()

    async def test_targeted_still_omitted_stops_without_regeneration(self):
        draft,initial,repair=self.targeted_fixture()
        self.mocks([PLAN,draft,initial,{'units':[],'complete':True,'missing':[]}])
        out=await self.a.run_agent('DBMS advantages',mode='deep')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],4)
        self.assertNotIn('Database constraints',out['answer']); self.assertIn('Audit omitted unit 1; not verified.',out['issues'])
        self.a.multi_query_search.assert_awaited_once()

    async def test_targeted_respects_request_budget(self):
        draft,initial,repair=self.targeted_fixture()
        self.mocks([PLAN,draft,initial])
        with patch.dict(os.environ,{'WEB_MAX_LOGICAL_LLM_CALLS':'3'}):
            out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertEqual(out['logical_llm_calls'],3); self.assertEqual(out['verdict'],'PARTIAL')
        self.assertNotIn('Database constraints',out['answer'])

    def test_targeted_cannot_overwrite_explicit_rejection(self):
        draft,initial,repair=self.targeted_fixture()
        units,_=self.a.validate_draft(draft,EVIDENCE)
        initial['units'][1]={'id':2,'ok':False,'reason':'Unsupported mechanism'}
        accepted,*_=self.a.review_available_units(initial,units,EVIDENCE)
        repair['units'].append({'id':2,'ok':True,'support':[['1:1',[3]]]})
        with self.assertRaisesRegex(ValueError,'unexpected or duplicate ID'):
            self.a.merge_targeted_review(initial,repair,units,EVIDENCE,accepted)

    def test_targeted_conflicting_previously_accepted_claim_removed(self):
        draft,initial,repair=self.targeted_fixture()
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,*_=self.a.review_available_units(initial,units,EVIDENCE)
        repair['conflicting_reviewed_ids']=[2]
        _,(updated,complete,gaps,omitted)=self.a.merge_targeted_review(initial,repair,units,EVIDENCE,accepted)
        self.assertEqual({u['id'] for u in updated},{1,3}); self.assertFalse(complete); self.assertFalse(omitted)
        self.assertIn('Contradiction flagged by targeted evidence review.',gaps)

    def test_targeted_conflicts_remove_all_old_units_even_if_repair_omits(self):
        draft,initial,repair=self.targeted_fixture()
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,*_=self.a.review_available_units(initial,units,EVIDENCE)
        repair.update(units=[],conflicting_reviewed_ids=[2,3],complete=False)
        _,(updated,complete,gaps,omitted)=self.a.merge_targeted_review(initial,repair,units,EVIDENCE,accepted)
        self.assertFalse(updated); self.assertFalse(complete); self.assertTrue(omitted)

    def test_targeted_invalid_support_does_not_become_pass(self):
        draft,initial,repair=self.targeted_fixture()
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,*_=self.a.review_available_units(initial,units,EVIDENCE)
        repair['units'][0]['support']=[['9:9',[1]]]
        _,(updated,complete,gaps,omitted)=self.a.merge_targeted_review(initial,repair,units,EVIDENCE,accepted)
        self.assertEqual({u['id'] for u in updated},{2,3}); self.assertFalse(complete)
        self.assertTrue(any('Unknown or duplicate' in gap for gap in gaps))

    def test_targeted_unresolved_missing_requirements_remain(self):
        draft,initial,repair=self.targeted_fixture()
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,*_=self.a.review_available_units(initial,units,EVIDENCE)
        repair.update(complete=False,missing=['workflow detail'])
        _,(updated,complete,gaps,omitted)=self.a.merge_targeted_review(initial,repair,units,EVIDENCE,accepted)
        self.assertFalse(complete); self.assertEqual(len(updated),3)
        self.assertIn('definition',gaps); self.assertIn('workflow detail',gaps)

    def test_structured_render_uses_only_valid_labels_and_citations(self):
        draft,initial,repair=self.targeted_fixture()
        draft['units'][2]['section']='invented heading [99]'
        units,_=self.a.validate_draft(draft,EVIDENCE)
        self.assertNotIn('section',units[2])
        text=self.a.render(list(reversed(units)),EVIDENCE,structured=True)
        self.assertTrue(text.startswith('**Definition**'))
        self.assertIn('**How it works**',text); self.assertIn('**Additional details**',text)
        self.assertNotIn('invented heading',text); self.assertEqual(text.count('[1]'),3)
        self.assertEqual(self.a.render([units[0]],EVIDENCE,structured=True),units[0]['text']+' [1]')

    async def test_labeled_broad_draft_cannot_pass_without_core_facets(self):
        draft,initial,repair=self.targeted_fixture()
        # Enough units for quick mode, but all have optional-facet labels.
        for unit in draft['units']: unit['section']='benefits'
        audit={**repair,'units':initial['units']+repair['units']}
        self.mocks([{**PLAN,'mode':'quick'},draft,audit])
        out=await self.a.run_agent('Explain me DBMS',mode='quick')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],3)
        self.assertIn('Core explanatory section not verified: Definition.',out['issues'])
        self.assertIn('Core explanatory section not verified: How it works.',out['issues'])
        self.assertEqual(self.a.ask.call_args_list[1].args[1]['required_sections'],['definition','mechanism'])

    async def test_missing_verification_key_detected_before_search(self):
        self.mocks([PLAN])
        with patch.object(self.a,'groq_client_for',side_effect=self.a.ProviderError('Missing verification credential')):
            out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'ERROR'); self.assertIn('Configuration',out['recovery_error'])
        self.a.multi_query_search.assert_not_awaited()
    async def test_total_search_budget_stops_another_round(self):
        self.mocks([PLAN],evidence=[([], 'bm25')])
        self.a.multi_query_search.return_value=[]
        # Simulate a stage that consumed all of its time allocation.
        tick=[0]
        def clock():
            tick[0]+=30
            return tick[0]
        with patch.object(self.a.time,'perf_counter',side_effect=clock),patch.dict(os.environ,{'DDGS_TOTAL_SEARCH_TIMEOUT':'25'}):
            result=await self.a.run_agent('DBMS advantages')
        self.a.multi_query_search.assert_awaited_once()
        self.assertEqual(result['rounds'],1); self.assertFalse(result['verified'])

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

    def test_context_windows_keep_lead_and_workflow(self):
        lead='RAG systems follow a five-stage process:'
        body='1. Retrieve relevant documents.\n2. Rank the retrieved evidence.\n3. Add evidence to the prompt.\n4. Generate the answer.\n5. Return cited results.'
        text=('Background information about retrieval and language models. '*8)+'\n\n## Workflow\n'+lead+'\n'+body+'\n\n'+('Additional information about practical deployments. '*20)
        chunks=self.e.context_passages(text)
        self.assertTrue(any(lead in c and body in c for c in chunks))
        self.assertTrue(all(c in text and len(c.split())<=90 for c in chunks))
        self.assertEqual(chunks,self.e.context_passages(text))

    def test_context_windows_cover_long_paragraph(self):
        text=' '.join('word'+str(i) for i in range(500))
        chunks=self.e.context_passages(text)
        self.assertTrue(all(c in text and len(c.split())<=90 for c in chunks))
        self.assertEqual(set(text.split()),{w for c in chunks for w in c.split()})

    def test_pin_exact_prior_passage_with_budget(self):
        previous=[{**PAGE,'passages':[{'id':'1:1','text':PAGE['content']}]}]
        other={**PAGE,'id':2,'url':'https://example.org/security','content':'Security controls allow database administrators to restrict access to sensitive customer records.'}
        with patch.object(self.e,'count',side_effect=len):
            evidence,_=self.e.select_compact('security',['security controls'],[PAGE,other],'smart',previous=previous,required=['1:1'])
        self.assertIn('1:1',self.a.index_evidence(evidence)); self.assertIn('2:1',self.a.index_evidence(evidence))
        self.assertLessEqual(len(self.e.packed(self.e.evidence_view(evidence))),1400)

    def test_audit_explicit_citation_repair(self):
        ev=[*EVIDENCE,{**PAGE,'id':2,'url':'https://example.org/integrity','passages':[{'id':'2:1','text':'Database constraints enforce data integrity and valid references.'}]}]
        units,_=self.a.validate_draft(DRAFT,ev)
        review={**REVIEW,'units':[{'id':1,'ok':True,'refs':['2:1'],'quotes':[{'id':'2:1','quote':'Database constraints enforce data integrity and valid references.'}]}]}
        accepted,complete,_=self.a.validate_review(review,units,ev)
        self.assertTrue(complete); self.assertEqual(self.a.render(accepted,ev),'Database constraints enforce data integrity. [2]')
        review['units'][0]['refs']=['9:1']
        self.assertFalse(self.a.validate_review(review,units,ev)[0])

    def test_audit_cannot_silently_change_citation(self):
        ev=[*EVIDENCE,{**PAGE,'id':2,'url':'https://example.org/integrity','passages':[{'id':'2:1','text':PAGE['content']}]}]
        units,_=self.a.validate_draft(DRAFT,ev)
        review={**REVIEW,'units':[{'id':1,'ok':True,'quotes':[{'id':'2:1','quote':'Database constraints enforce data integrity and valid references.'}]}]}
        self.assertFalse(self.a.validate_review(review,units,ev)[0])

    def test_carry_only_same_exact_passage(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        changed=[{**PAGE,'passages':[{'id':'1:1','text':'A different passage with the same identifier.'}]}]
        self.assertFalse(self.a.carry_reviewed(units,EVIDENCE,changed,[]))
        self.assertEqual(self.a.carry_reviewed(units,EVIDENCE,EVIDENCE,[]),units)

    async def test_repair_adds_points_and_reaudits_prior(self):
        plan={**PLAN,'mode':'quick'}
        partial={**REVIEW,'complete':False,'missing':['security']}
        draft2={'units':[{'text':'Security mechanisms restrict access to authorized users.','refs':['1:1']}],'missing':[]}
        review2={**REVIEW,'units':[REVIEW['units'][0],{'id':2,'ok':True,'quotes':[{'id':'1:1','quote':'Security mechanisms restrict access to authorized users.'}]}]}
        self.mocks([plan,DRAFT,partial,draft2,review2],evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25')])
        out=await self.a.run_agent('DBMS advantages',mode='auto')
        self.assertEqual(out['verdict'],'PASS'); self.assertIn('data integrity',out['answer']); self.assertIn('Security mechanisms',out['answer'])
        self.assertEqual(out['logical_llm_calls'],5); self.assertEqual(out['attempt_history'][-1]['accepted_units'],2)
        self.assertEqual(self.a.select_compact.call_args_list[-1].kwargs['required'],['1:1'])
        self.assertEqual(len(self.a.ask.call_args_list[-1].args[1]['units']),2)

    async def test_latest_review_rejection_overrides_old_snapshot(self):
        plan={**PLAN,'mode':'quick'}
        partial={**REVIEW,'complete':False,'missing':['old gap']}
        reject={'units':[{'id':1,'ok':False,'quotes':[],'reason':'Contradicted by selected evidence'}],'complete':False,'missing':[]}
        self.mocks([plan,DRAFT,partial,DRAFT,reject],evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25')])
        out=await self.a.run_agent('DBMS advantages',mode='auto')
        self.assertFalse(out['verified']); self.assertNotIn('old gap',out['issues']); self.assertIn('Contradicted by selected evidence',out['issues'])

    async def test_snapshot_diagnostics_match_returned_answer(self):
        plan={**PLAN,'mode':'quick'}; partial={**REVIEW,'complete':False,'missing':['security']}
        self.mocks([plan,DRAFT,partial,RuntimeError('repair failed')],evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25')])
        out=await self.a.run_agent('DBMS advantages',mode='auto')
        self.assertEqual(out['issues'],['security']); self.assertIn('Generation',out['recovery_error']); self.assertTrue(out['verified'])


    async def test_new_pages_disable_unaudited_old_fallback(self):
        partial={**REVIEW,'complete':False,'missing':['security']}
        other={**PAGE,'id':2,'url':'https://example.org/new','content':'Additional sources contain other information about database systems.'}
        other_ev=[{**other,'passages':[{'id':'2:1','text':other['content']}]}]
        self.mocks([PLAN,DRAFT,partial,DRAFT,partial,RuntimeError('new evidence review unavailable')],
                   evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25'),(other_ev,'bm25')])
        self.a.multi_query_search.side_effect=[[{'url':PAGE['url'],'title':PAGE['title']}],[{'url':other['url'],'title':other['title']}]]
        self.a.crawl_web.side_effect=[[PAGE],[other]]
        with patch.dict(os.environ,{'WEB_MAX_LOGICAL_LLM_CALLS':'7'}):
            result=await self.a.run_agent('DBMS advantages')
        self.assertEqual(result['rounds'],2); self.assertFalse(result['verified']); self.assertEqual(result['evidence'],[])

    def compact_review(self, spans, pid='1:1', **extra):
        return {'units':[{'id':1,'ok':True,'support':[[pid,spans]],**extra}], 'complete':True,'missing':[]}

    def test_numbered_evidence_exact_source_text(self):
        view=self.a.audit_evidence_view(EVIDENCE)
        spans=view[0]['passages'][0]['spans']
        self.assertEqual([n for n,t in spans],list(range(1,len(spans)+1)))
        self.assertTrue(all(t in PAGE['content'] for _,t in spans))
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        accepted,complete,_=self.a.validate_review(self.compact_review([4]),units,EVIDENCE)
        self.assertTrue(complete); self.assertEqual(accepted[0]['refs'],['1:1'])

    def test_invalid_span_ids_fail_closed(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        for spans in ([0],[99],[True],[1,1],[],['4']):
            accepted,complete,gaps=self.a.validate_review(self.compact_review(spans),units,EVIDENCE)
            self.assertFalse(accepted); self.assertFalse(complete); self.assertTrue(gaps)

    def test_invalid_passage_and_conflicting_refs_rejected(self):
        units,_=self.a.validate_draft(DRAFT,EVIDENCE)
        for review in (self.compact_review([1],pid='9:9'),self.compact_review([4],refs=['9:9'])):
            self.assertFalse(self.a.validate_review(review,units,EVIDENCE)[0])

    def test_numbered_support_still_checks_numbers(self):
        units,_=self.a.validate_draft({'units':[{'text':'Database constraints prevent 99% of errors.','refs':['1:1']}]},EVIDENCE)
        self.assertFalse(self.a.validate_review(self.compact_review([4]),units,EVIDENCE)[0])

    def test_numbered_support_explicit_citation_correction(self):
        ev=[{**PAGE,'passages':[{'id':'1:1','text':'Database transactions provide atomicity and consistent updates.'},
                                {'id':'1:2','text':'Database constraints enforce data integrity and valid references.'}]}]
        units,_=self.a.validate_draft(DRAFT,ev)
        accepted,complete,_=self.a.validate_review(self.compact_review([1],pid='1:2'),units,ev)
        self.assertTrue(complete); self.assertEqual(accepted[0]['refs'],['1:2'])

    async def test_numbered_audit_three_call_path(self):
        self.mocks([PLAN,DRAFT,self.compact_review([4])])
        out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PASS'); self.assertEqual(out['logical_llm_calls'],3)
        self.assertIn('spans',self.a.ask.call_args_list[-1].args[1]['evidence'][0]['passages'][0])

    async def test_length_retry_once(self):
        self.mocks([PLAN,DRAFT,RuntimeError('Incomplete LLM response: length'),self.compact_review([4])])
        with patch.dict(os.environ,{'WEB_AUDIT_LENGTH_RETRY':'1'}):
            out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PASS'); self.assertEqual(out['logical_llm_calls'],4)
        self.assertEqual(self.a.ask.call_args_list[-1].args[2],2200)
        self.assertEqual(self.a.ask.call_args_list[-1].args[1],self.a.ask.call_args_list[-2].args[1])

    async def test_length_retry_explicit_quick_disabled(self):
        self.mocks([{**PLAN,'mode':'quick'},DRAFT,RuntimeError('Incomplete LLM response: length')])
        out=await self.a.run_agent('DBMS advantages',mode='quick')
        self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],3)

    async def test_persistent_truncation_never_publishes_unreviewed(self):
        err=RuntimeError('Incomplete LLM response: length')
        self.mocks([PLAN,DRAFT,err,err])
        with patch.dict(os.environ,{'WEB_AUDIT_LENGTH_RETRY':'1'}):
            out=await self.a.run_agent('DBMS advantages')
        self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],4)
        self.assertIn('Verification',out['recovery_error'])

    async def test_audit_schema_retry_once(self):
        self.mocks([PLAN,DRAFT,{'units':[],'complete':True,'missing':[]},self.compact_review([4])])
        result=await self.a.run_agent('DBMS advantages')
        self.assertEqual(result['verdict'],'PASS')
        self.assertEqual(result['logical_llm_calls'],4)
        feedback=self.a.ask.call_args_list[-1].args[1]
        self.assertEqual(feedback['schema_feedback'],'Audit omitted units')
        self.assertEqual(feedback['required_unit_ids'],[1])

    async def test_audit_schema_error_reported_without_repair_in_quick(self):
        self.mocks([{**PLAN,'mode':'quick'},DRAFT,{'units':[],'complete':True,'missing':[]}])
        result=await self.a.run_agent('DBMS advantages',mode='quick')
        self.assertFalse(result['verified']);self.assertEqual(result['logical_llm_calls'],3)
        self.assertIn('Audit omitted units',result['recovery_error'])

    async def test_invalid_audit_twice_fails_closed(self):
        bad={'units':[],'complete':True,'missing':[]}
        self.mocks([PLAN,DRAFT,bad,bad])
        result=await self.a.run_agent('DBMS advantages')
        self.assertFalse(result['verified']);self.assertEqual(result['logical_llm_calls'],4)
        self.assertIn('Audit omitted units',result['recovery_error'])


    async def test_false_clarification_recovers_without_model_retry(self):
        self.a.ask=AsyncMock(return_value={'clarification':'No clarification needed.'})
        plan=await self.a.plan_request('explain me RAG',mode='auto')
        self.assertEqual(plan['clarification'],''); self.assertEqual(plan['mode'],'smart')
        self.assertEqual(len(plan['queries']),2); self.a.ask.assert_awaited_once()

    async def test_instruction_not_clarification_in_deep(self):
        self.a.ask=AsyncMock(return_value={'clarification':'Provide a comprehensive overview of AI.'})
        plan=await self.a.plan_request('explain me AI',mode='deep')
        self.assertEqual(plan['mode'],'deep'); self.assertEqual(len(plan['queries']),3)
        self.assertFalse(plan['clarification'])

    async def test_actual_ambiguity_clarifies(self):
        self.a.ask=AsyncMock(return_value={'clarification':'Which document do you mean?'})
        plan=await self.a.plan_request('explain this document',mode='auto')
        self.assertEqual(plan['clarification'],'Which document do you mean?')

    async def test_planner_timeout_local_only_for_clear_topic(self):
        self.a.ask=AsyncMock(side_effect=TimeoutError())
        plan=await self.a.plan_request('explain me AI',mode='auto')
        self.assertEqual(plan['query'],'explain me AI')
        with self.assertRaises(TimeoutError): await self.a.plan_request('explain my account',mode='auto')
        with self.assertRaises(TimeoutError): await self.a.plan_request('explain this',mode='auto')

    async def test_definition_only_plan_expands(self):
        self.a.ask=AsyncMock(return_value={'query':'Define AI','mode':'quick','objectives':['AI definition'],'queries':['AI definition'],'clarification':'No clarification needed.'})
        plan=await self.a.plan_request('explain me AI',mode='auto')
        self.assertEqual(plan['query'],'explain me AI'); self.assertEqual(plan['mode'],'smart')
        self.assertEqual(len(plan['queries']),2); self.assertGreaterEqual(len(plan['objectives']),3)

    async def test_broad_one_unit_cannot_pass(self):
        self.mocks([{**PLAN,'mode':'quick'},DRAFT,REVIEW])
        result=await self.a.run_agent('explain me DBMS',mode='quick')
        self.assertEqual(result['verdict'],'PARTIAL'); self.assertTrue(result['verified'])
        self.assertIn('at least 3',result['issues'][0]); self.assertEqual(result['logical_llm_calls'],3)

    async def test_broad_complete_supported_answer_passes(self):
        texts=['Database management systems reduce redundancy through shared storage and controlled access.', 'Transactions provide atomicity and consistent updates.', 'Security mechanisms restrict access to authorized users.']
        draft={'units':[{'text':t,'refs':['1:1']} for t in texts],'missing':[]}
        audit={'units':[{'id':i,'ok':True,'support':[['1:1',[i]]]} for i in range(1,4)],'complete':True,'missing':[]}
        self.mocks([{**PLAN,'mode':'quick'},draft,audit])
        result=await self.a.run_agent('explain me DBMS',mode='quick')
        self.assertEqual(result['verdict'],'PASS'); self.assertEqual(result['logical_llm_calls'],3)
        self.assertEqual(result['answer'].count('[1]'),3)

    def test_depth_guard_respects_narrow_requests(self):
        self.assertEqual(self.a.minimum_units('explain me AI','deep'),5)
        self.assertEqual(self.a.minimum_units('explain me AI in one sentence','deep'),1)
        self.assertEqual(self.a.minimum_units('explain why RAG reduces hallucination','smart'),1)
        self.assertIsNone(self.a.educational_topic('explain my password'))

    async def test_redis_cache_typo_with_explicit_context(self):
        self.a.ask=AsyncMock(return_value={'query':'Explain Redis Cache','mode':'smart','objectives':['cache'],'queries':['Redis cache'],'clarification':''})
        plan=await self.a.plan_request('explain me Radis Cache',mode='auto')
        self.assertEqual(plan['query'],'Explain Redis Cache')
        self.assertTrue(all('Redis' in q and 'Radis' not in q for q in plan['queries']))

    async def test_redis_followup_uses_cited_context(self):
        history=[{'role':'user','content':'explain me Radis Cache'}, {'role':'assistant','content':'Redis is an in-memory key-value store. [1]'}]
        self.a.ask=AsyncMock(return_value={'query':'explain me Radis','mode':'deep','objectives':['RADIS spectroscopy'],'queries':['RADIS spectroscopy'],'clarification':''})
        plan=await self.a.plan_request('explain me Radis',history=history,mode='deep')
        self.assertEqual(plan['query'],'Explain Redis')
        self.assertTrue(all('Redis' in q and 'spectroscopy' not in q for q in plan['queries']))
        self.assertTrue(all('Redis' in o for o in plan['objectives']))

    def test_standalone_radis_not_globally_rewritten(self):
        self.assertEqual(self.a.contextual_topic('RADIS',[]),'RADIS')
        self.assertEqual(self.a.contextual_topic('RADIS spectroscopy',[]),'RADIS spectroscopy')

    def test_cpu_deep_adaptive_skips_bge(self):
        with patch.dict(os.environ,{'WEB_RERANKER_DEVICE':'cpu'}), patch.object(self.e,'score_pairs') as score:
            _,backend=self.e.select_compact('database constraints',[],[PAGE],'deep')
            self.assertEqual(backend,'bm25');score.assert_not_called()

    def test_reranker_cache_reuses_exact_pairs(self):
        cache={}
        scorer=Mock(side_effect=lambda pairs:[.8]*len(pairs))
        for _ in range(2):
            self.e.select_compact('database constraints',[],[PAGE],'deep',scorer=scorer,rank_cache=cache)
        scorer.assert_called_once()

    async def test_no_new_pages_stops_repeated_ranking(self):
        partial={**REVIEW,'complete':False,'missing':['security']}
        self.mocks([{**PLAN,'mode':'deep'},DRAFT,partial,DRAFT,partial],evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25')])
        result=await self.a.run_agent('DBMS advantages',mode='deep')
        self.assertEqual(result['verdict'],'PARTIAL')
        self.assertEqual(self.a.select_compact.call_count,2)
        self.assertEqual(result['rounds'],2)

    def test_smart_depth_target(self):
        self.assertEqual(self.a.minimum_units('explain me Redis','smart'),4)
        self.assertEqual(self.a.target_units('explain me Redis','smart'),6)
        self.assertEqual(self.a.target_units('explain me Redis','deep'),7)


    def duplicate_fixture(self, complete=True, missing=None, target=2):
        texts=['Database management systems reduce redundancy through shared storage and controlled access.', 'Transactions provide atomicity and consistent updates.', 'Security mechanisms restrict access to authorized users.', 'Database constraints enforce data integrity and valid references.', 'Transactions ensure atomic updates.']
        draft={'units':[{'text':t,'refs':['1:1']} for t in texts],'missing':[]}
        review={'units':[{'id':i,'ok':True,'support':[['1:1',[i]]]} for i in range(1,5)]+[{'id':5,'ok':False,'reason':f'redundant with unit {target}'}],'complete':complete,'missing':missing or []}
        return draft,review

    async def test_redundant_units_pass_without_research_if_complete(self):
        draft,audit=self.duplicate_fixture()
        self.mocks([PLAN,draft,audit]); out=await self.a.run_agent('explain me DBMS',mode='auto')
        self.assertEqual(out['verdict'],'PASS'); self.assertEqual(out['logical_llm_calls'],3)
        self.assertEqual(out['answer'].count('[1]'),4); self.assertFalse(out['issues'])
        self.a.multi_query_search.assert_awaited_once()

    async def test_redundancy_only_incomplete_stops_as_partial(self):
        draft,audit=self.duplicate_fixture(complete=False)
        self.mocks([PLAN,draft,audit]); out=await self.a.run_agent('explain me DBMS',mode='auto')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],3)
        self.assertEqual(out['answer'].count('[1]'),4); self.a.multi_query_search.assert_awaited_once()

    def test_duplicate_target_must_be_verified(self):
        draft,audit=self.duplicate_fixture(target=5)
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,complete,gaps=self.a.validate_review(audit,units,EVIDENCE)
        self.assertFalse(complete); self.assertTrue(gaps)
        self.assertFalse(self.a.redundant_only_review(audit,accepted,units))

    def test_duplicate_does_not_override_missing_requirements(self):
        draft,audit=self.duplicate_fixture(missing=['backup and recovery'])
        units,_=self.a.validate_draft(draft,EVIDENCE)
        accepted,complete,gaps=self.a.validate_review(audit,units,EVIDENCE)
        self.assertFalse(complete); self.assertIn('backup and recovery',gaps)
        self.assertFalse(self.a.redundant_only_review(audit,accepted,units))

    async def test_stable_technical_snapshot_survives_new_page_audit_failure(self):
        draft,audit=self.duplicate_fixture(missing=['backup and recovery'])
        other={**PAGE,'id':2,'url':'https://example.org/new','content':'Database recovery is another area of research.'}
        other_ev=[*EVIDENCE,{**other,'passages':[{'id':'2:1','text':other['content']}]}]
        class RateLimitError(RuntimeError): status_code=429
        self.mocks([PLAN,draft,audit,draft,audit,draft,RateLimitError('quota exhausted')],evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25'),(other_ev,'bm25')])
        self.a.multi_query_search.side_effect=[[{'url':PAGE['url'],'title':PAGE['title']}],[{'url':other['url'],'title':other['title']}]]
        self.a.crawl_web.side_effect=[[PAGE],[other]]
        with patch.dict(os.environ,{'WEB_MAX_LOGICAL_LLM_CALLS':'7'}):
            out=await self.a.run_agent('explain me DBMS',mode='auto')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],7)
        self.assertEqual(out['evidence'],EVIDENCE); self.assertIn('Newly retrieved pages could not be audited',out['answer']); self.assertIn('429',out['recovery_error'])

    def test_older_snapshot_eligibility_is_conservative(self):
        for q in ['explain me Bloom Filter','explain me Redis Cache','explain me DBMS']:
            self.assertTrue(self.a.stable_technical_explanation(q),q)
        for q in ['explain me latest AI','explain me AI cancer diagnosis','explain me AI regulations','explain me my database','explain me tax law','explain me stock prices','DBMS advantages']:
            self.assertFalse(self.a.stable_technical_explanation(q),q)


    def test_draft_salvage_rejects_invalid_reference_and_inline_citation(self):
        draft={'units':[DRAFT['units'][0],{'text':'Invented source','refs':['9:9']},
                        {'text':'Inline [9]','refs':['1:1']}], 'missing':[]}
        units,missing,dropped=self.a.draft_available_units(draft,EVIDENCE)
        self.assertEqual(dropped,2)
        self.assertEqual(units,self.a.validate_draft(DRAFT,EVIDENCE)[0])
        self.assertEqual(missing,[])

    async def test_valid_draft_siblings_audited_before_partial_publication(self):
        draft={'units':[DRAFT['units'][0],{'text':'Invented claim','refs':['9:9']}], 'missing':[]}
        self.mocks([PLAN,draft,REVIEW])
        out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],3)
        self.assertTrue(out['verified']); self.assertNotIn('Invented claim',out['answer'])
        self.assertEqual(len(self.a.ask.call_args_list[-1].args[1]['units']),1)
        self.assertIn('malformed draft',out['recovery_error'])

    async def test_malformed_draft_retry_reserves_audit(self):
        self.mocks([PLAN,{'units':'wrong'},DRAFT,REVIEW])
        out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PASS'); self.assertEqual(out['logical_llm_calls'],4)
        self.assertEqual(self.a.ask.call_args_list[2].args[1]['schema_feedback'],'Invalid draft units')

    async def test_invalid_draft_twice_does_not_publish_or_audit(self):
        self.mocks([PLAN,{'units':'wrong'},{'units':[]}])
        out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'ERROR'); self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],3)
        self.assertIn('DraftSchemaError',out['recovery_error'])

    async def test_quick_bad_draft_does_not_retry(self):
        self.mocks([{**PLAN,'mode':'quick'},{'units':[]}])
        out=await self.a.run_agent('DBMS advantages',mode='quick')
        self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],2)

    async def test_smart_default_budget_returns_partial_before_second_search(self):
        incomplete={**REVIEW,'complete':False,'missing':['security']}
        self.mocks([PLAN,DRAFT,incomplete,DRAFT,incomplete],evidence=[(EVIDENCE,'bm25')]*2)
        out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],5)
        self.assertIn('budget reached',out['recovery_error']); self.a.multi_query_search.assert_awaited_once()

    async def test_budget_reserves_audit_on_structural_retry(self):
        self.mocks([PLAN,{'units':[]}])
        with patch.dict(os.environ,{'WEB_MAX_LOGICAL_LLM_CALLS':'3'}):
            out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],2)

    async def test_budget_stops_audit_schema_retry_at_cap(self):
        self.mocks([PLAN,DRAFT,{'units':[],'complete':True,'missing':[]}])
        with patch.dict(os.environ,{'WEB_MAX_LOGICAL_LLM_CALLS':'3'}):
            out=await self.a.run_agent('DBMS advantages',mode='smart')
        self.assertFalse(out['verified']); self.assertEqual(out['logical_llm_calls'],3)

    async def test_no_actionable_gap_stops_partial_not_pass(self):
        incomplete={**REVIEW,'complete':False,'missing':[]}
        self.mocks([PLAN,DRAFT,incomplete])
        out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],3)
        self.a.multi_query_search.assert_awaited_once()

    async def test_all_invalid_positive_references_preserve_prior_snapshot(self):
        incomplete={**REVIEW,'complete':False,'missing':['security']}
        invalid={**REVIEW,'units':[{'id':1,'ok':True,'support':[['9:9',[1]]]}]}
        self.mocks([PLAN,DRAFT,incomplete,DRAFT,invalid],evidence=[(EVIDENCE,'bm25')]*2)
        out=await self.a.run_agent('DBMS advantages')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['evidence'],EVIDENCE)
        self.assertIn('valid support references',out['recovery_error'])
        self.assertEqual(out['issues'],['security'])

    def test_workflow_plan_does_not_require_unrelated_applications(self):
        q='Explain me working of Ingestion and Embeddings'
        plan=self.a.local_educational_plan(self.a.educational_topic(q),q,'smart')
        self.assertEqual(plan['query'],q)
        self.assertTrue(all(not x.lower().startswith('working of') for x in plan['queries']))
        self.assertFalse(any('applications' in x for x in plan['objectives']))
        self.assertTrue(any('workflow' in x for x in plan['objectives']))

    def test_older_snapshot_allowlist_covers_only_specific_new_topics(self):
        for q in ['Explain me working of Ingestion and Embeddings','Explain me BGE-M3 embeddings','Explain me Reciprocal Rank Fusion']:
            self.assertTrue(self.a.stable_technical_explanation(q),q)
        for q in ['Explain me latest BGE-M3 embeddings','Explain me RRF','Explain me ingestion and embeddings for medical diagnosis']:
            self.assertFalse(self.a.stable_technical_explanation(q),q)

    async def test_bge_generation_failure_after_new_pages_uses_earlier_evidence(self):
        draft,audit=self.duplicate_fixture(missing=['further detail'])
        other={**PAGE,'id':2,'url':'https://example.org/new','content':'Additional evidence about the topic.'}
        other_ev=[*EVIDENCE,{**other,'passages':[{'id':'2:1','text':other['content']}]}]
        self.mocks([{**PLAN,'mode':'deep'},draft,audit,draft,audit,{'units':'bad'}],
                   evidence=[(EVIDENCE,'bm25'),(EVIDENCE,'bm25'),(other_ev,'bm25')])
        self.a.multi_query_search.side_effect=[[{'url':PAGE['url'],'title':PAGE['title']}],[{'url':other['url'],'title':other['title']}]]
        self.a.crawl_web.side_effect=[[PAGE],[other]]
        out=await self.a.run_agent('Explain me BGE-M3 embeddings',mode='deep')
        self.assertEqual(out['verdict'],'PARTIAL'); self.assertEqual(out['logical_llm_calls'],6)
        self.assertEqual(out['evidence'],EVIDENCE); self.assertIn('Newly retrieved pages could not be audited',out['answer'])
        self.assertIn('DraftSchemaError',out['recovery_error'])

    def test_explicit_quick_cannot_increase_call_budget(self):
        with patch.dict(os.environ,{'WEB_MAX_LOGICAL_LLM_CALLS':'9'}):
            self.assertEqual(self.a.logical_call_budget('quick','quick'),3)
            self.assertEqual(self.a.logical_call_budget('deep','deep'),9)


    def test_exact_duplicate_cross_host_keeps_document_like_source(self):
        blog={**PAGE,'id':1,'url':'https://example.org/article'}
        paper={**PAGE,'id':2,'url':'https://arxiv.org/abs/1234.5678'}
        ev,_=self.e.select_compact('Database constraints',[],[blog,paper],'smart')
        self.assertEqual([row['id'] for row in ev],[2])
        self.assertEqual(self.e.document_hint('https://example.org/personal-blog'),0)

    def test_duplicate_source_does_not_displace_existing_required_id(self):
        paper={**PAGE,'id':2,'url':'https://arxiv.org/abs/1234.5678'}
        ev,_=self.e.select_compact('Database constraints',[],[PAGE,paper],'smart',previous=EVIDENCE,required=['1:1'])
        self.assertEqual([row['id'] for row in ev],[1])
        self.assertEqual(ev[0]['passages'][0]['id'],'1:1')

    def test_document_hint_does_not_turn_unrelated_evidence_relevant(self):
        other={**PAGE,'id':2,'url':'https://arxiv.org/abs/1234.5678','content':'Orchids display diverse floral adaptations and pollination patterns across tropical habitats and climates.'}
        ev,_=self.e.select_compact('Database constraints',[],[PAGE,other],'smart')
        self.assertEqual([row['id'] for row in ev],[1])


class ProviderGatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import llm_gateway
        self.g=llm_gateway
        self.env=patch.dict(os.environ,{'WEB_PLANNER_PROVIDER':'cohere','WEB_GENERATOR_PROVIDER':'groq',
            'WEB_VERIFIER_PROVIDER':'groq','WEB_LLM_FALLBACK':'1','COHERE_API_KEY':'test-key-only'},clear=False)
        self.env.start();self.addCleanup(self.env.stop)

    async def test_cohere_planner_groq_generator_and_verifier(self):
        groq=AsyncMock(return_value=({'result':'ok'},120,20))
        with patch.object(self.g,'cohere_request',return_value=(PLAN,200,40)) as cohere:
            result=await self.g.route_json('planning','plan',{},650,groq)
            self.assertEqual(result,PLAN);groq.assert_not_awaited()
            await self.g.route_json('generation','draft',{},1000,groq)
            await self.g.route_json('verification','audit',{},1300,groq)
            self.assertEqual(cohere.call_count,1);self.assertEqual(groq.await_count,2)

    async def test_one_cross_provider_fallback_on_rate_limit(self):
        groq=AsyncMock(return_value=(PLAN,100,50))
        with patch.object(self.g,'cohere_request',side_effect=self.g.ProviderError('limited',status=429,retryable=True)) as cohere:
            result=await self.g.route_json('planning','plan',{},650,groq)
        self.assertEqual(result,PLAN);groq.assert_awaited_once();cohere.assert_called_once()

    async def test_invalid_plan_falls_back_once(self):
        groq=AsyncMock(return_value=(PLAN,100,50))
        with patch.object(self.g,'cohere_request',return_value=({'queries':[]},1,1)):
            self.assertEqual(await self.g.route_json('planning','plan',{},650,groq),PLAN)
        groq.assert_awaited_once()

    async def test_fallback_disabled(self):
        groq=AsyncMock()
        with patch.dict(os.environ,{'WEB_LLM_FALLBACK':'0'}), patch.object(self.g,'cohere_request',side_effect=self.g.ProviderError('limited',status=429,retryable=True)):
            with self.assertRaises(self.g.ProviderError): await self.g.route_json('planning','plan',{},650,groq)
        groq.assert_not_awaited()

    async def test_auth_errors_do_not_trigger_fallback(self):
        groq=AsyncMock()
        with patch.object(self.g,'cohere_request',side_effect=self.g.ProviderError('auth',status=401)):
            with self.assertRaises(self.g.ProviderError): await self.g.route_json('planning','plan',{},650,groq)
        groq.assert_not_awaited()

    async def test_cohere_verifier_not_allowed(self):
        groq=AsyncMock()
        with patch.dict(os.environ,{'WEB_VERIFIER_PROVIDER':'cohere'}):
            with self.assertRaises(self.g.ProviderError): await self.g.route_json('verification','audit',{},1300,groq)
        groq.assert_not_awaited()

    def test_cohere_v2_response_and_request_shape(self):
        import json
        from unittest.mock import MagicMock
        body={'finish_reason':'COMPLETE','message':{'content':[{'type':'text','text':json.dumps(PLAN)}]},'meta':{'tokens':{'input_tokens':100,'output_tokens':50}}}
        opener=MagicMock();opener.open.return_value.__enter__.return_value.read.return_value=json.dumps(body).encode()
        with patch.object(self.g.urllib.request,'build_opener',return_value=opener):
            plan,i,o=self.g.cohere_request('Return JSON',{'question':'DBMS'},650)
        self.assertEqual((plan,i,o),(PLAN,100,50))
        request=opener.open.call_args.args[0]
        self.assertEqual(request.full_url,'https://api.cohere.com/v2/chat')
        self.assertEqual(request.get_header('Authorization'),'Bearer test-key-only')
        self.assertEqual(json.loads(request.data)['response_format'],{'type':'json_object'})

    def test_missing_key_never_calls_network(self):
        with patch.dict(os.environ,{'COHERE_API_KEY':''}),patch.object(self.g.urllib.request,'build_opener') as open_mock:
            with self.assertRaises(self.g.ProviderError): self.g.cohere_request('Return JSON',{},650)
        open_mock.assert_not_called()

    async def test_planning_local_recovery_does_not_consume_groq(self):
        groq=AsyncMock()
        with patch.object(self.g,'cohere_request',side_effect=self.g.ProviderError('timeout',retryable=True)):
            with self.assertRaises(self.g.ProviderError):
                await self.g.route_json('planning','plan',{'local_plan_available':True},650,groq)
        groq.assert_not_awaited()

    def test_cohere_v2_usage(self):
        import json
        from unittest.mock import MagicMock
        body={'finish_reason':'COMPLETE','message':{'content':[{'type':'text','text':json.dumps(PLAN)}]},'usage':{'tokens':{'input_tokens':321,'output_tokens':45}}}
        opener=MagicMock();opener.open.return_value.__enter__.return_value.read.return_value=json.dumps(body).encode()
        with patch.object(self.g.urllib.request,'build_opener',return_value=opener):
            plan,i,o=self.g.cohere_request('Return JSON',{},650)
        self.assertEqual((i,o),(321,45))


class FixedGroqKeyTests(unittest.IsolatedAsyncioTestCase):
    """Verify task routing using synthetic credentials and mocked SDK only."""
    def setUp(self):
        import token_budget as tb
        self.tb=tb
        self.env=patch.dict(os.environ,{
            'GROQ_API_KEY':'mock-primary-only',
            'GROQ_API_KEY_01':'mock-verifier-only',
            'GROQ_MODEL':'openai/gpt-oss-120b',
            'WEB_PLANNER_PROVIDER':'cohere',
            'WEB_GENERATOR_PROVIDER':'groq',
            'WEB_VERIFIER_PROVIDER':'groq',
            'WEB_PROVIDER_DEBUG':'0',
            'WEB_TOKEN_DEBUG':'0',
            'WEB_LLM_FALLBACK':'1',
            'WEB_REQUEST_TOKEN_BUDGET':'7000',
            'WEB_MAX_COMPLETION_TOKENS':'2400',
            'WEB_RATE_LIMIT_RETRIES':'0'},clear=False)
        self.env.start(); self.addCleanup(self.env.stop)
        self.clients={}
        def fake_groq(*,api_key,max_retries,timeout):
            self.assertEqual(max_retries,0)
            self.assertGreaterEqual(timeout,1)
            create=AsyncMock(return_value=types.SimpleNamespace(
                choices=[types.SimpleNamespace(finish_reason='stop',message=types.SimpleNamespace(content='{"result":"ok"}'))],
                usage=types.SimpleNamespace(prompt_tokens=100,completion_tokens=20)))
            raw=types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
            self.clients[api_key]=raw
            return raw
        mods={'groq':types.SimpleNamespace(AsyncGroq=fake_groq),
              'dotenv':types.SimpleNamespace(load_dotenv=lambda:None),
              'search':types.SimpleNamespace(multi_query_search=AsyncMock()),
              'crawl':types.SimpleNamespace(crawl_web=AsyncMock()),
              'citations':types.SimpleNamespace(extract_citations=lambda x:[])}
        self.stack=patch.dict(sys.modules,mods);self.stack.start();self.addCleanup(self.stack.stop)
        for name in ('llm','adaptive','claims'):sys.modules.pop(name,None)
        self.llm=importlib.import_module('llm');self.a=importlib.import_module('adaptive')
        self.addCleanup(lambda:[sys.modules.pop(n,None) for n in ('llm','adaptive','claims')])
        self.est=patch.object(tb,'input_estimate',return_value=500);self.est.start();self.addCleanup(self.est.stop)
        tb._daily_cooldowns.clear();self.addCleanup(tb._daily_cooldowns.clear)
    def api(self,key):
        return self.clients[key].chat.completions.create
    async def test_generation_and_all_verification_calls_use_fixed_keys(self):
        await self.a.ask(self.a.DRAFT,{},1000)
        await self.a.ask(self.a.AUDIT,{},1300)
        await self.a.ask(self.a.AUDIT,{'schema_feedback':'retry'},1500)
        self.assertEqual(self.api('mock-primary-only').await_count,1)
        self.assertEqual(self.api('mock-verifier-only').await_count,2)
        self.assertEqual(self.api('mock-verifier-only').call_args.kwargs['model'],self.llm.MODEL)
    async def test_cohere_planning_does_not_use_groq(self):
        with patch('llm_gateway.cohere_request',return_value=(PLAN,100,20)):
            self.assertEqual(await self.a.ask(self.a.PLAN,{},650),PLAN)
        self.api('mock-primary-only').assert_not_awaited()
        self.assertNotIn('mock-verifier-only',self.clients)
    async def test_groq_planner_fallback_uses_primary_only(self):
        with patch('llm_gateway.cohere_request',side_effect=self.a.ProviderError('unavailable',retryable=True)):
            await self.a.ask(self.a.PLAN,{},650)
        self.api('mock-primary-only').assert_awaited_once()
        self.assertNotIn('mock-verifier-only',self.clients)
    async def test_missing_secondary_key_fails_closed(self):
        with patch.dict(os.environ,{'GROQ_API_KEY_01':''}):
            with self.assertRaisesRegex(self.a.ProviderError,'GROQ_API_KEY_01 is missing'):
                await self.a.ask(self.a.AUDIT,{},1300)
        self.api('mock-primary-only').assert_not_awaited()
    async def test_identical_key_rejected(self):
        with patch.dict(os.environ,{'GROQ_API_KEY_01':'mock-primary-only'}):
            with self.assertRaisesRegex(self.a.ProviderError,'different credential'):
                await self.a.ask(self.a.AUDIT,{},1300)
        self.api('mock-primary-only').assert_not_awaited()
    async def test_verification_rate_limit_never_switches_to_primary(self):
        class Limited(Exception):
            status_code=429
        self.llm.groq_client_for('verification')
        self.api('mock-verifier-only').side_effect=Limited('tokens per minute')
        with self.assertRaises(Limited): await self.a.ask(self.a.AUDIT,{},1300)
        self.api('mock-verifier-only').assert_awaited_once()
        self.api('mock-primary-only').assert_not_awaited()
    async def test_shared_daily_cooldown_not_bypassed(self):
        self.tb._daily_cooldowns[self.llm.MODEL]=self.tb.time.monotonic()+60
        with self.assertRaises(self.tb.DailyQuotaError): await self.a.ask(self.a.DRAFT,{},1000)
        with self.assertRaises(self.tb.DailyQuotaError): await self.a.ask(self.a.AUDIT,{},1300)
        self.api('mock-primary-only').assert_not_awaited()
        self.api('mock-verifier-only').assert_not_awaited()

class RetryWaitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import token_budget as tb
        self.tb=tb
        tb._transient_cooldowns.clear(); tb._daily_cooldowns.clear()
        self.addCleanup(tb._transient_cooldowns.clear); self.addCleanup(tb._daily_cooldowns.clear)
        self.kw={'model':'openai/gpt-oss-120b','messages':[{'role':'user','content':'q'}], 'max_completion_tokens':512}

    def limited(self,delay):
        class Limited(RuntimeError): status_code=429
        e=Limited('transient rate limit'); e.response=types.SimpleNamespace(headers={'retry-after':str(delay)})
        return e

    async def test_long_wait_cooldown_no_retry_or_key_switch(self):
        api=AsyncMock(side_effect=self.limited(23)); other=AsyncMock(return_value='ok')
        with patch.dict(os.environ,{'WEB_MAX_RATE_LIMIT_WAIT':'5'}), patch.object(self.tb,'input_estimate',return_value=500), patch.object(self.tb.asyncio,'sleep',AsyncMock()) as sleep, patch.object(self.tb.time,'monotonic',return_value=100):
            with self.assertRaises(self.tb.RateLimitCooldownError): await self.tb.budgeted_create(api,**self.kw)
            with self.assertRaises(self.tb.RateLimitCooldownError): await self.tb.budgeted_create(other,**self.kw)
            sleep.assert_not_awaited(); api.assert_awaited_once(); other.assert_not_awaited()
        with patch.object(self.tb.time,'monotonic',return_value=124),patch.object(self.tb,'input_estimate',return_value=500):
            self.assertEqual(await self.tb.budgeted_create(other,**self.kw),'ok')

    async def test_short_wait_obeys_provider_interval(self):
        api=AsyncMock(side_effect=[self.limited(0),'ok'])
        with patch.dict(os.environ,{'WEB_MAX_RATE_LIMIT_WAIT':'5','WEB_RATE_LIMIT_RETRIES':'1'}),patch.object(self.tb,'input_estimate',return_value=500):
            self.assertEqual(await self.tb.budgeted_create(api,**self.kw),'ok')
        self.assertEqual(api.await_count,2)

    async def test_no_retry_still_records_cooldown(self):
        api=AsyncMock(side_effect=self.limited(2))
        with patch.dict(os.environ,{'WEB_RATE_LIMIT_RETRIES':'0'}),patch.object(self.tb,'input_estimate',return_value=500):
            with self.assertRaises(self.tb.RateLimitCooldownError): await self.tb.budgeted_create(api,**self.kw)
        self.assertIsNotNone(self.tb.transient_quota_message(self.kw['model']))
        api.assert_awaited_once()

if __name__=='__main__': unittest.main()
