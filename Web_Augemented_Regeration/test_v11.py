"""Offline tests of temporal metadata and supplemental discovery."""
import importlib
import json
import sys
import types
import unittest
from datetime import date
from unittest.mock import AsyncMock, patch
from freshness import extract_dates, temporal_window, parse_date, source_metadata
from source_quality import source_hint, choose_diverse

TODAY=date(2026,12,25)

def meta(name, value): return f'<meta property="{name}" content="{value}">'
def row(i,host='example.org',score=90):
    return {'url':f'https://{host}/{i}','title':str(i),'score':score,'snippet':''}

class Dates(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(temporal_window('news today'),'w')
        self.assertEqual(temporal_window('updates this month'),'m')
        self.assertEqual(temporal_window('latest Python release'),'y')
        self.assertIsNone(temporal_window('define binary trees'))
        self.assertIsNone(temporal_window('current policy as of 2020'))
        self.assertIsNone(temporal_window('latest events in 1999'))
    def test_iso_only(self):
        self.assertEqual(parse_date('2026-12-24T23:30:00+05:30'),'2026-12-24')
        for raw in ['12/11/2026','yesterday','2026-02-30','2026',None]: self.assertIsNone(parse_date(raw))
    def test_explicit_metadata(self):
        m=extract_dates(meta('article:published_time','2026-11-01')+meta('article:modified_time','2026-12-01'),today=TODAY)
        self.assertEqual(m['published_date'],'2026-11-01'); self.assertEqual(m['modified_date'],'2026-12-01')
        self.assertEqual(m['date_evidence'][0]['origin'],'meta:article:published_time')
    def test_jsonld_article(self):
        html='<script type="application/ld+json">'+json.dumps({'@graph':[{'@type':'Organization','datePublished':'1990-01-01'},{'@type':'NewsArticle','datePublished':'2026-12-20','dateModified':'2026-12-21'}]})+'</script>'
        m=extract_dates(html,today=TODAY)
        self.assertEqual(m['published_date'],'2026-12-20'); self.assertEqual(m['modified_date'],'2026-12-21')
    def test_multiple_articles_ambiguous(self):
        html='<script type="application/ld+json">'+json.dumps([{'@type':'Article','datePublished':'2026-01-01'},{'@type':'Article','datePublished':'2026-02-01'}])+'</script>'
        self.assertIsNone(extract_dates(html,today=TODAY)['published_date'])
    def test_conflicting_dates(self):
        m=extract_dates(meta('article:published_time','2026-11-01')+meta('article:published_time','2026-12-01'),today=TODAY)
        self.assertIsNone(m['published_date']); self.assertEqual(len(m['date_evidence']),2); self.assertIn('conflicting published dates',m['date_warnings'])
    def test_future_and_order(self):
        self.assertIsNone(extract_dates(meta('article:published_time','2099-01-01'),today=TODAY)['published_date'])
        m=extract_dates(meta('article:published_time','2026-12-01')+meta('article:modified_time','2026-11-01'),today=TODAY)
        self.assertIsNone(m['modified_date']);self.assertIn('modified before publication',m['date_warnings'])
    def test_generic_dates_not_publication(self):
        m=extract_dates('<time datetime="2026-12-01">event</time><meta name="date" content="2026-12-02">',today=TODAY)
        self.assertIsNone(m['published_date']); self.assertIsNone(m['modified_date'])
    def test_retrieval_not_publication(self):
        m=source_metadata(types.SimpleNamespace(html='',metadata={}), 'https://www.example.org/a','2026-12-25T00:00:00+00:00')
        self.assertEqual(m['date_status'],'unknown'); self.assertEqual(m['domain'],'example.org'); self.assertIsNone(m['published_date'])
    def test_source_hint_not_suffix_spoof(self):
        self.assertIn('government-domain',source_hint('https://cbic.gov.in/a'))
        self.assertIn('unclassified',source_hint('https://cbic.gov.in.example.org/a'))
    def test_diversity_soft_and_reserved(self):
        a,b,c=row(1,score=99),row(2,score=95),row(3,'other.org',94)
        self.assertEqual(choose_diverse([a,b,c],[a],2),[a,c])
        self.assertEqual(choose_diverse([a,b,c],[a,b],2),[a,b])
        d=row(4,'other.org',70)
        self.assertEqual(choose_diverse([a,b,d],[a],2),[a,b])

class SearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ctx=patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=object)})
        ctx.start(); self.addCleanup(ctx.stop);sys.modules.pop('search',None)
        self.search=importlib.import_module('search')
    async def test_supplemental_not_double_counted(self):
        a,b,c=row(1),row(2),row(3)
        with patch.object(self.search,'search_web',AsyncMock(side_effect=[[a,b],[a,c],[b]])) as mock:
            result=await self.search.multi_query_search(['latest release','official docs'],timelimit='y')
        self.assertEqual(mock.await_count,3)
        self.assertEqual(mock.call_args_list[1].kwargs['timelimit'],'y')
        self.assertEqual({r['url'] for r in result},{a['url'],b['url'],c['url']})
        by={r['url']:r for r in result}
        self.assertAlmostEqual(by[a['url']]['rrf_score'],1/61)
        self.assertEqual(set(by[b['url']]['query_ranks']),{'latest release','official docs'})
    async def test_recent_failure_retains_unfiltered(self):
        a=row(1)
        with patch.object(self.search,'search_web',AsyncMock(side_effect=[[a],[]])):
            result=await self.search.multi_query_search(['latest release'],timelimit='y')
        self.assertEqual(result[0]['url'],a['url'])
    async def test_static_no_supplemental(self):
        with patch.object(self.search,'search_web',AsyncMock(return_value=[row(1)])) as mock:
            await self.search.multi_query_search(['binary trees'])
        mock.assert_awaited_once_with('binary trees',max_results=5)

class ContextTests(unittest.TestCase):
    def test_context_includes_metadata_and_all_sources(self):
        fake=types.SimpleNamespace(AsyncGroq=lambda **kw:None)
        with patch.dict(sys.modules,{'groq':fake,'dotenv':types.SimpleNamespace(load_dotenv=lambda:None)}):
            sys.modules.pop('llm',None); llm=importlib.import_module('llm')
            sources=[{**row(i),'id':i,'content':f'content {i}','published_date':'2026-12-01' if i==1 else None} for i in (1,2)]
            text=llm.build_context(sources)
            self.assertIn('SOURCE [2]',text);self.assertIn('"published_date": null',text); self.assertIn('2026-12-01',text)

if __name__=='__main__': unittest.main()
