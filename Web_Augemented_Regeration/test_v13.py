"""Offline V13 tests: exact reference checks and research stopping behaviour."""
import importlib
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

from research_coverage import (objective_plan, validate_coverage, gap_issues,
                               conflict_ids, retain_conflicts, plan_objectives, audit_coverage)


def source(i, text, pid=None):
    return {'id':i,'title':f'Page {i}','url':f'https://example.com/{i}',
            'content':text,'passages':[{'id':pid or f'{i}:1','text':text}]}


def ref(i, quote):
    return {'passage_id':f'{i}:1','quote':quote}


def row(i, status, refs=(), units=(), reason='Test judgment'):
    return {'id':i,'status':status,'reason':reason,'evidence':list(refs),'answer_units':list(units)}


class CoverageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ctx=patch.dict(sys.modules,{'groq':types.SimpleNamespace(AsyncGroq=lambda **kw:None),
                                    'dotenv':types.SimpleNamespace(load_dotenv=lambda:None)})
        ctx.start();self.addCleanup(ctx.stop)
        self.a=source(1,'The plan costs $20 per month.')
        self.b=source(2,'The plan costs $30 per month.')
        self.c=source(3,'The plan includes storage.')
        self.objectives=objective_plan('Compare price and storage',['Price','Storage'])
        self.answer='The plan costs $20. [1]\nThe plan includes storage. [3]'
        self.price=ref(1,self.a['content']); self.storage=ref(3,self.c['content'])
        self.complete=[row(1,'COVERED',[self.price,self.storage],[1,2]),
                       row(2,'COVERED',[self.price],[1]),row(3,'COVERED',[self.storage],[2])]

    def validate(self,rows):
        return validate_coverage(self.objectives,self.answer,[self.a,self.b,self.c],{'objectives':rows})

    def test_original_always_retained_and_dedup(self):
        self.assertEqual(objective_plan('Original',['original',' Price ','price']),[
            {'id':1,'objective':'Original','scope':'whole_question'},
            {'id':2,'objective':'Price','scope':'requirement'}])

    def test_complete(self):
        report=self.validate(self.complete)
        self.assertTrue(report['complete']);self.assertTrue(report['meaningful'])

    def test_missing_objective_not_complete(self):
        report=self.validate([row(1,'PARTIAL',[self.price],[1]),self.complete[1],row(3,'MISSING')])
        self.assertFalse(report['complete']);self.assertTrue(report['meaningful'])
        self.assertIn('Storage',gap_issues(report)[0])

    def test_whole_question_blocks_omitted_requirement(self):
        report=self.validate([row(1,'PARTIAL',[self.price],[1]),*self.complete[1:]])
        self.assertFalse(report['complete'])

    def test_missing_and_duplicate_ids(self):
        for rows in (self.complete[:-1],self.complete+[self.complete[0]]):
            with self.assertRaises(ValueError): self.validate(rows)

    def test_fabricated_quote(self):
        with self.assertRaises(ValueError):self.validate([row(1,'COVERED',[ref(1,'Invented quotation')],[1]),*self.complete[1:]])

    def test_uncited_reference(self):
        with self.assertRaises(ValueError):self.validate([self.complete[0],row(2,'COVERED',[ref(2,self.b['content'])],[1]),self.complete[2]])

    def test_conflicting_requires_distinct_passages(self):
        with self.assertRaises(ValueError):self.validate([self.complete[0],row(2,'CONFLICTING',[self.price,self.price]),self.complete[2]])

    def test_identical_quotes_not_conflict(self):
        clone=source(4,self.a['content'])
        with self.assertRaises(ValueError):
            validate_coverage(self.objectives,self.answer,[self.a,self.c,clone],{'objectives':[
                self.complete[0],row(2,'CONFLICTING',[self.price,ref(4,clone['content'])]),self.complete[2]]})

    def test_conflict_priority_and_pin(self):
        report=self.validate([row(1,'PARTIAL',[self.price],[1]),row(2,'CONFLICTING',[self.price,ref(2,self.b['content'])]),row(3,'MISSING')])
        self.assertFalse(report['complete']);self.assertIn('CONFLICTING',gap_issues(report)[0])
        self.assertEqual(conflict_ids(report),['1:1','2:1'])
        retained=retain_conflicts([self.c],[self.a,self.b],conflict_ids(report))
        self.assertEqual({s['id'] for s in retained},{1,2,3})
        self.assertIn(self.b['content'],retained[-1]['content'])

    def test_pin_into_same_source(self):
        new=source(1,'Another passage.','1:2')
        merged=retain_conflicts([new],[self.a],['1:1'])
        self.assertEqual(len(merged),1);self.assertEqual(merged[0]['passage_count'],2)
        self.assertEqual([p['id'] for p in merged[0]['passages']],['1:2','1:1'])
        self.assertEqual(new['content'],'Another passage.')

    async def test_no_evidence_no_model_call(self):
        with patch('research_coverage._request',AsyncMock()) as mock:
            report=await audit_coverage('question',self.objectives,'',[])
        mock.assert_not_awaited();self.assertFalse(report['meaningful'])

    async def test_invalid_model_output_fails_closed(self):
        with patch('research_coverage._request',AsyncMock(return_value={'objectives':[]})):
            report=await audit_coverage('question',self.objectives,self.answer,[self.a,self.b,self.c])
        self.assertFalse(report['valid']);self.assertFalse(report['complete'])

    async def test_plan_fallback(self):
        with patch('research_coverage._request',AsyncMock(side_effect=RuntimeError('offline'))):
            plan=await plan_objectives('Original',[{'objective':'Original user request','query':'Original'},
                                                  {'objective':'Price','query':'price'}])
        self.assertEqual([o['objective'] for o in plan],['Original','Price'])


class AgentCoverageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.a=source(1,'The plan costs $20 per month.')
        self.b=source(2,'The plan includes storage.')
        create=AsyncMock()
        client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        self.search=AsyncMock(side_effect=[[self.a],[self.b]])
        self.crawl=AsyncMock(side_effect=[[self.a],[self.b]])
        ctx=patch.dict(sys.modules,{'groq':types.SimpleNamespace(AsyncGroq=lambda **kw:client),
           'dotenv':types.SimpleNamespace(load_dotenv=lambda:None),
           'query':types.SimpleNamespace(rewrite_query=AsyncMock(side_effect=lambda q:q)),
           'search':types.SimpleNamespace(multi_query_search=self.search),
           'ranking':types.SimpleNamespace(rank_websites=AsyncMock(side_effect=lambda query,results,top_k:results)),
           'crawl':types.SimpleNamespace(crawl_web=self.crawl),
           'evidence':types.SimpleNamespace(select_evidence=lambda **kw:kw['sources'])})
        ctx.start();self.addCleanup(ctx.stop)
        for n in ('llm','claims','verification','agent'):sys.modules.pop(n,None)
        self.agent=importlib.import_module('agent')
        self.objectives=objective_plan('Price and storage?',['Price','Storage'])
        self.agent.plan_initial_queries=AsyncMock(return_value=[{'query':'Price and storage?','objective':'Original user request'}])
        self.agent.plan_objectives=AsyncMock(return_value=self.objectives)
        self.agent.generate_answer=AsyncMock(return_value='Draft [1]')
        self.agent.verify_and_repair=AsyncMock(return_value={'verified':True,'verdict':'PASS','issues':[],'answer':'Corrected answer [1]'})
        self.agent.plan_followup=AsyncMock(return_value=['storage official docs'])
        self.agent.verify_partial=AsyncMock(return_value={'verified':True,'verdict':'PARTIAL','issues':['Missing storage'],'answer':'The plan costs $20. [1]'})
        self.partial=validate_coverage(self.objectives,'The plan costs $20. [1]',[self.a],{'objectives':[
            row(1,'PARTIAL',[ref(1,self.a['content'])],[1]),row(2,'COVERED',[ref(1,self.a['content'])],[1]),row(3,'MISSING')]})
        self.complete={**self.partial,'complete':True,'objectives':[{**o,'status':'COVERED'} for o in self.partial['objectives']]}

    async def test_pass_blocked_until_coverage_complete(self):
        self.agent.audit_coverage=AsyncMock(side_effect=[self.partial,self.complete])
        out=await self.agent.run_agent('Price and storage?',max_rounds=2)
        self.assertEqual(out['verdict'],'PASS');self.assertEqual(out['rounds'],2)
        self.assertEqual(len(out['coverage_history']),2)
        self.assertEqual(self.agent.audit_coverage.call_args_list[0].args[2],'Corrected answer [1]')
        self.assertIn('Storage',self.agent.plan_followup.call_args.args[1][0])
        self.agent.verify_partial.assert_not_awaited()

    async def test_partial_after_budget_and_disclosure(self):
        self.agent.audit_coverage=AsyncMock(return_value=self.partial)
        out=await self.agent.run_agent('Price and storage?',max_rounds=1)
        self.assertTrue(out['verified']);self.assertEqual(out['verdict'],'PARTIAL')
        self.assertIn('Unresolved requirements:\n- Storage',out['answer'])
        self.assertEqual(out['coverage_history'][-1]['stage'],'final_partial')

    async def test_audit_error_not_published(self):
        self.agent.audit_coverage=AsyncMock(return_value={'valid':False,'complete':False,'meaningful':False,
                                                   'objectives':[],'error':'Audit failed'})
        out=await self.agent.run_agent('Price and storage?',max_rounds=3)
        self.assertFalse(out['verified']);self.assertEqual(out['verdict'],'ERROR')
        self.agent.verify_partial.assert_not_awaited();self.agent.plan_followup.assert_not_awaited()

    async def test_no_supported_subset_not_published(self):
        missing={**self.partial,'meaningful':False,'objectives':[{**o,'status':'MISSING'} for o in self.partial['objectives']]}
        self.agent.audit_coverage=AsyncMock(side_effect=[self.partial,missing])
        out=await self.agent.run_agent('Price and storage?',max_rounds=1)
        self.assertFalse(out['verified'])

if __name__=='__main__': unittest.main()
