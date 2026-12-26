import asyncio
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock
from evaluation import (load_dataset, evaluate_case, summarize, citation_integrity,
                        append_json, read_run, make_review, read_scores)

class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cases, _ = load_dataset()
        self.case = self.cases[0]
        self.agent = AsyncMock(return_value={'answer':'Evidence [1]', 'verified':True,'verdict':'PASS',
            'evidence':[{'id':1,'url':'https://example.org','title':'Example','content':'Evidence'}],
            'rounds':1,'queries':['Agentic AI']})

    def test_dataset(self):
        self.assertEqual(len(self.cases),100)
        self.assertEqual(Counter(c['category'] for c in self.cases),{'technical':15,'general':10,'current':15,'complex':20,'ambiguity':10,'comparison':10,'false_premise':10,'numerical':5,'followup':5})
        self.assertTrue(all(c['criteria'] and c['question'] for c in self.cases))

    def test_citations(self):
        self.assertTrue(citation_integrity('Claim [1]',[{'id':1,'url':'x'}])['valid'])
        self.assertFalse(citation_integrity('Claim [1][99]',[{'id':1,'url':'x'}])['valid'])
        self.assertFalse(citation_integrity('Claim 【1†L3-L4】',[{'id':1,'url':'x'}])['valid'])

    async def test_research(self):
        r=await evaluate_case(self.case,2,1,self.agent,None)
        self.agent.assert_awaited_once_with(self.case['question'],max_rounds=2)
        self.assertEqual(r['status'],'PASS')
        self.assertTrue(r['citation_integrity']['valid'])
        self.assertIsNone(summarize([r])['human_review']['correctness']['percent'])

    async def test_partial(self):
        self.agent.return_value['verdict']='PARTIAL'
        r=await evaluate_case(self.case,2,1,self.agent,None)
        s=summarize([r]); self.assertEqual(s['web_answer_rate']['percent'],100)
        self.assertEqual(s['model_pass_rate']['percent'],0)

    async def test_followup(self):
        case=self.cases[-1]
        router=AsyncMock(return_value={'route':'web','query':'Why does the Moon have phases?'})
        r=await evaluate_case(case,2,1,self.agent,router)
        self.agent.assert_awaited_once_with('Why does the Moon have phases?',max_rounds=2)
        self.assertEqual(summarize([r])['routing_accuracy_on_router_cases']['percent'],100)

    async def test_clarify(self):
        case=next(c for c in self.cases if c['expected_route']=='clarify')
        router=AsyncMock(return_value={'route':'clarify','clarification':'Which Apple?'})
        r=await evaluate_case(case,2,1,self.agent,router)
        self.agent.assert_not_awaited(); self.assertEqual(r['status'],'CLARIFY')

    async def test_timeout(self):
        async def slow(*a,**kw): await asyncio.sleep(1)
        r=await evaluate_case(self.case,2,.01,slow,None)
        self.assertEqual(r['status'],'TIMEOUT')
        self.assertEqual(summarize([r])['web_answer_rate']['percent'],0)

    async def test_api_error(self):
        self.agent.side_effect=RuntimeError('mock error')
        r=await evaluate_case(self.case,2,1,self.agent,None)
        self.assertEqual(r['status'],'ERROR')

    async def test_review(self):
        r=await evaluate_case(self.case,2,1,self.agent,None)
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run.jsonl'; review=Path(d)/'review.csv'
            append_json(run,{'type':'manifest','selected_ids':[r['id']]}); append_json(run,r)
            _,rows=read_run(run); make_review(run,review)
            with review.open(newline='') as f:
                reader=csv.DictReader(f); fields=reader.fieldnames; data=list(reader)
            self.assertEqual(data[0]['freshness'],'')
            data[0].update(correctness='1',factual_claims='2',supported_claims='1',cited_claims='2',citation_instances='2',correct_citations='1')
            with review.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
            s=summarize(rows,read_scores(review,rows))
            self.assertEqual(s['human_review']['correctness']['percent'],50)
            self.assertEqual(s['human_review']['unsupported_claim_rate']['percent'],50)
            data[0]['supported_claims']='3'
            with review.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
            with self.assertRaises(ValueError): read_scores(review,rows)

    async def test_adaptive_uses_current_planner_without_legacy_router(self):
        case=self.cases[-1]; router=AsyncMock(side_effect=AssertionError('Legacy router must not run'))
        self.agent.return_value.update(research_plan={'query':'Resolved standalone question'},logical_llm_calls=3)
        r=await evaluate_case(case,2,1,self.agent,router,engine='adaptive')
        self.agent.assert_awaited_once_with(case['question'],max_rounds=2,mode='smart',history=case['history'])
        router.assert_not_awaited(); self.assertEqual(r['resolved_query'],'Resolved standalone question')
        self.assertEqual(r['logical_llm_calls'],3)

    async def test_adaptive_clarification(self):
        case=next(c for c in self.cases if c['expected_route']=='clarify')
        self.agent.return_value.update(verdict='CLARIFY',verified=False,answer='Which one?',evidence=[])
        r=await evaluate_case(case,1,1,self.agent,None,engine='adaptive')
        self.assertEqual((r['status'],r['actual_route']),('CLARIFY','clarify'))

if __name__=='__main__': unittest.main()
