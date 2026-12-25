"""Offline claim audit and integration tests. No live model or internet calls."""
import importlib
import json
import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch


def source(i, text):
    return {'id':i,'title':f'Page {i}','url':f'https://example.com/{i}',
            'content':text,'passages':[{'id':f'{i}:4','text':text}]}


def reply(obj):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(finish_reason='stop',
        message=types.SimpleNamespace(content=json.dumps(obj) if isinstance(obj,dict) else obj))])


def claim(excerpt='The plan costs $20.', pid='1:4', quote='The plan costs $20 per month.', status='SUPPORTED'):
    return {'answer_excerpt':excerpt,'status':status,'reason':'Mocked entailment judgment',
            'evidence':[{'passage_id':pid,'quote':quote}]}


def data(*claims, uid=1, kind='factual'):
    return {'units':[{'id':uid,'kind':kind,'claims':list(claims)}]}


class ClaimTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.create=AsyncMock()
        client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create)))
        ctx=patch.dict(sys.modules,{'groq':types.SimpleNamespace(AsyncGroq=lambda **kw:client),
                                     'dotenv':types.SimpleNamespace(load_dotenv=lambda:None)})
        ctx.start(); self.addCleanup(ctx.stop)
        for name in ('llm','claims','verification'):
            sys.modules.pop(name,None)
        self.c=importlib.import_module('claims'); self.v=importlib.import_module('verification')
        self.sources=[source(1,'The plan costs $20 per month.'),source(2,'The plan does not include unlimited storage.')]
        self.index=self.c.passage_index(self.sources)
        self.answer='The plan costs $20. [1]'
        self.units=self.c.answer_units(self.answer)

    def validate(self,obj,units=None):
        return self.c.validate_audit(units or self.units,obj,self.index)

    def test_exact_support(self):
        result=self.validate(data(claim()))
        self.assertTrue(result['valid']); self.assertEqual(result['claims'][0]['evidence'][0]['source_id'],1)

    def test_fabricated_quote(self):
        self.assertFalse(self.validate(data(claim(quote='The plan costs $20 per year.')))['valid'])

    def test_mismatched_citation(self):
        self.assertFalse(self.validate(data(claim(pid='2:4',quote=self.sources[1]['content'])))['valid'])

    def test_numeric_mismatch_even_with_supported_label(self):
        units=self.c.answer_units('The plan costs $200. [1]')
        self.assertFalse(self.validate(data(claim(excerpt='The plan costs $200.')),units)['valid'])

    def test_numeric_normalization(self):
        self.assertEqual(self.c.numeric_literals('1,000.00 [2]'),self.c.numeric_literals('1000'))
        self.assertNotEqual(self.c.numeric_literals('20'),self.c.numeric_literals('200'))

    def test_uncovered_numeric_claim(self):
        units=self.c.answer_units('The plan costs $20. It has 500 GB. [1]')
        self.assertFalse(self.validate(data(claim()),units)['valid'])

    def test_missing_unit_and_duplicate(self):
        with self.assertRaises(ValueError): self.validate(data(claim()),self.c.answer_units(self.answer+'\nAnother fact.'))
        bad=data(claim()); bad['units']*=2
        with self.assertRaises(ValueError): self.validate(bad)

    def test_uncited_factual_and_nonfactual_skip(self):
        self.assertFalse(self.validate(data(claim()),self.c.answer_units('The plan costs $20.'))['valid'])
        self.assertFalse(self.validate(data(kind='nonfactual'))['valid'])

    def test_contradiction(self):
        self.assertFalse(self.validate(data(claim(status='CONTRADICTED')))['valid'])

    def test_unused_citation(self):
        self.assertFalse(self.validate(data(claim()),self.c.answer_units(self.answer+'[2]'))['valid'])

    def test_passage_provenance(self):
        s=source(1,'Original evidence');s['passages'][0]['text']='Fabricated evidence'
        with self.assertRaises(ValueError):self.c.passage_index([s])
        legacy=source(1,'Original evidence');legacy['passages'][0].pop('text')
        self.assertEqual(self.c.passage_index([legacy])['1:1']['text'],'Original evidence')

    def test_citation_line(self):
        self.assertEqual(len(self.c.answer_units('## Pricing\nThe plan costs $20.\n[1]')),2)
        self.assertEqual(self.c.answer_units('The plan costs $20.\n[1]')[0]['text'],self.answer)

    async def test_gate_success_and_optional_model(self):
        self.create.side_effect=[reply({'verdict':'PASS','issues':[]}),reply(data(claim()))]
        with patch.dict(os.environ,{'WEB_VERIFIER_MODEL':'test-audit-model'}):
            out=await self.v.verify_and_repair('Price?',self.answer,self.sources)
        self.assertTrue(out['verified']);self.assertTrue(out['claim_audit']['valid'])
        self.assertEqual(self.create.call_args.kwargs['model'],'test-audit-model')
        self.assertNotIn('reasoning_effort',self.create.call_args.kwargs)

    async def test_failed_audit_triggers_revision(self):
        self.create.side_effect=[reply({'verdict':'PASS','issues':[]}),reply(data(claim(quote='Invented evidence'))),
             reply(self.answer),reply({'verdict':'PASS','issues':[]}),reply(data(claim()))]
        out=await self.v.verify_and_repair('Price?',self.answer,self.sources)
        self.assertTrue(out['verified']);self.assertEqual(out['revisions'],1)

    async def test_partial_cannot_bypass_audit(self):
        self.create.side_effect=[reply(self.answer),reply({'verdict':'PARTIAL','issues':['Missing storage']}),
                                 reply(data(claim(quote='Invented evidence')))]
        out=await self.v.verify_partial('Price and storage?',self.answer,self.sources,['Missing storage'])
        self.assertFalse(out['verified'])

    async def test_malformed_audit_fails_closed(self):
        self.create.side_effect=[reply({'verdict':'PASS','issues':[]}),reply({'units':[]})]
        out=await self.v.verify_and_repair('Price?',self.answer,self.sources)
        self.assertFalse(out['verified']);self.assertEqual(out['verdict'],'ERROR')

    async def test_batch_coverage(self):
        lines=['Heading']*8+[self.answer]
        records=[{'id':i,'kind':'nonfactual','claims':[]} for i in range(1,9)] + data(claim(),uid=9)['units']
        batch=self.c.BATCH_SIZE
        self.create.side_effect=[reply({'units':records[i:i+batch]}) for i in range(0,len(records),batch)]
        out=await self.c.audit_claims('Price?','\n'.join(lines),self.sources)
        self.assertTrue(out['valid']);self.assertEqual(self.create.await_count,(len(records)+batch-1)//batch)

    async def test_budget_no_silent_truncation(self):
        out=await self.c.audit_claims('Price?','\n'.join([self.answer]*81),self.sources)
        self.assertFalse(out['valid']);self.create.assert_not_awaited()


if __name__=='__main__': unittest.main()
