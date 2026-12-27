import base64, importlib, os, sys, types, unittest, asyncio, threading, time
from unittest.mock import Mock, patch
from web_urls import clean_url, result_url, usable_page

class URLTests(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(clean_url('https://example.org/a?x=1'),'https://example.org/a?x=1')
    def test_duck_explicit(self):
        self.assertEqual(clean_url('/l/?uddg=https%3A%2F%2Fexample.org%2Fa'),'https://example.org/a')
    def test_opaque(self):
        with self.assertRaisesRegex(ValueError,'unresolved duckduckgo'):
            clean_url('https://duckduckgo.com/go/v1/opaque')
    def test_google(self):
        self.assertEqual(clean_url('https://www.google.com/url?q=https%3A%2F%2Fexample.org%2Fa'),'https://example.org/a')
    def test_bing(self):
        encoded=base64.urlsafe_b64encode(b'https://example.org/a').decode().rstrip('=')
        self.assertEqual(clean_url('https://www.bing.com/ck/a?u=a1'+encoded),'https://example.org/a')
    def test_other_fields(self):
        self.assertEqual(result_url({'href':'https://duckduckgo.com/go/v1/x','url':'https://example.org/a'}),'https://example.org/a')
        self.assertEqual(result_url({'link':'https://example.org/b'}),'https://example.org/b')
    def test_reject_nonpublic(self):
        for url in ['http://127.0.0.1/a','http://169.254.169.254/a','http://localhost/a','https://www.google.com/url?q=http%3A%2F%2F10.0.0.1']:
            with self.assertRaises(ValueError):clean_url(url)
    def test_no_guess(self):
        for row in [{'title':'example.org'},{'href':'/arbitrary'},{'href':'https://google.com/search?q=x'}]:
            with self.assertRaises(ValueError):result_url(row)
    def test_redirect_page(self):
        self.assertFalse(usable_page('https://www.bing.com/ck/a?u=x','words '*100))

class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_and_overfetch(self):
        text=Mock(side_effect=[[{'href':'https://duckduckgo.com/go/v1/x'}],[{'url':'https://example.org/a'}]])
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'google','DDGS_FALLBACK_BACKENDS':'bing,mojeek'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            out=await search.search_web('DBMS',1)
            self.assertEqual(out[0]['url'],'https://example.org/a')
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['google','bing'])
            self.assertEqual(text.call_args_list[0].kwargs['max_results'],2)
    async def test_success_no_fallback(self):
        text=Mock(return_value=[{'href':'https://example.org/a'}])
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'auto','DDGS_FALLBACK_BACKENDS':'bing,mojeek'}):
            sys.modules.pop('search',None);search=importlib.import_module('search')
            self.assertEqual(len(await search.search_web('DBMS',1)),1)
            self.assertEqual(text.call_count,1)


    async def test_old_configuration_cannot_request_removed_backends(self):
        text=Mock(side_effect=RuntimeError('search unavailable'))
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'duckduckgo','DDGS_FALLBACK_BACKENDS':'brave,duckduckgo,google,mojeek,yahoo,auto,bing,google'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(await search.search_web('DBMS',5),[])
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['bing','google'])

    async def test_defaults_bing_then_google(self):
        text=Mock(side_effect=[[],[{'href':'https://example.org/a'}]])
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{},clear=True):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(len(await search.search_web('DBMS',1,timelimit='w')),1)
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['bing','google'])
            self.assertTrue(all(c.kwargs['timelimit']=='w' for c in text.call_args_list))

    async def test_partial_primary_and_fallback_deduplicate(self):
        text=Mock(side_effect=[[{'href':'https://example.org/a'}],[{'href':'https://example.org/a'},{'href':'https://example.org/b'}]])
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':'google,brave'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            out=await search.search_web('DBMS',2)
            self.assertEqual([x['url'] for x in out],['https://example.org/a','https://example.org/b'])
            self.assertEqual([x['search_backend'] for x in out],['bing','google'])

    async def test_empty_fallback_disables_secondary(self):
        text=Mock(return_value=[])
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':''}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(await search.search_web('DBMS',5),[])
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['bing'])

    async def test_search_runs_queries_concurrently(self):
        # The barrier proves two blocking DDGS calls were actually in flight.
        barrier=threading.Barrier(2,timeout=2)
        def text(q,**kw):
            barrier.wait()
            return [{'href':'https://example.org/'+q}]
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':'','DDGS_TIMEOUT':'5','DDGS_STAGE_TIMEOUT':'15'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            out=await search.multi_query_search(['alpha','beta'],max_results=1)
            self.assertEqual({r['url'] for r in out},{'https://example.org/alpha','https://example.org/beta'})
    async def test_deadline_returns_completed_searches(self):
        release=threading.Event()
        def text(q,**kw):
            if q=='slow': release.wait(3)
            return [{'href':'https://example.org/'+q}]
        try:
            with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':'google','DDGS_TIMEOUT':'5','DDGS_STAGE_TIMEOUT':'15'}):
                sys.modules.pop('search',None); search=importlib.import_module('search')
                start=time.monotonic(); out=await search.multi_query_search(['fast','slow'],max_results=1,stage_timeout=.2)
                self.assertLess(time.monotonic()-start,1.5)
                self.assertEqual([r['url'] for r in out],['https://example.org/fast'])
        finally:
            release.set()
    async def test_deadline_preserves_partial_primary(self):
        release=threading.Event()
        def text(q,**kw):
            if kw['backend']=='google': release.wait(3)
            return [{'href':'https://example.org/'+kw['backend']}]
        try:
            with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':'google','DDGS_TIMEOUT':'5','DDGS_STAGE_TIMEOUT':'15'}):
                sys.modules.pop('search',None); search=importlib.import_module('search')
                out=await search.multi_query_search(['query'],max_results=2,stage_timeout=.2)
                self.assertEqual([r['url'] for r in out],['https://example.org/bing'])
        finally:
            release.set()
    async def test_recent_search_does_not_duplicate_rrf_vote(self):
        text=Mock(return_value=[{'href':'https://example.org/a'}])
        with patch.dict(sys.modules,{'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text))}),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':''}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            with patch.object(search,'fuse_results',wraps=search.fuse_results) as fuse:
                await search.multi_query_search(['query','query'],max_results=1,timelimit='w')
                self.assertEqual(len(fuse.call_args.args[0]),1)
            self.assertEqual(text.call_count,2)

if __name__=='__main__':unittest.main()
