import base64, importlib, os, sys, types, unittest, asyncio, threading, time, io
from contextlib import redirect_stdout, redirect_stderr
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

TEST_REGISTRY = {'text':{name:object() for name in ('brave','duckduckgo','grokipedia','mojeek','startpage','wikipedia','yahoo')}}


def fake_ddgs(text):
    return {'ddgs':types.SimpleNamespace(DDGS=lambda **kw:types.SimpleNamespace(text=text)),
            'ddgs.ddgs':types.SimpleNamespace(ENGINES=TEST_REGISTRY)}


class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_and_overfetch(self):
        text=Mock(side_effect=[[{'href':'https://duckduckgo.com/go/v1/x'}],[{'url':'https://example.org/a'}]])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'startpage','DDGS_FALLBACK_BACKENDS':'yahoo,mojeek'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            out=await search.search_web('DBMS',1)
            self.assertEqual(out[0]['url'],'https://example.org/a')
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['startpage','yahoo'])
            self.assertEqual(text.call_args_list[0].kwargs['max_results'],2)
    async def test_success_no_fallback(self):
        text=Mock(return_value=[{'href':'https://example.org/a'}])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'yahoo,mojeek'}):
            sys.modules.pop('search',None);search=importlib.import_module('search')
            self.assertEqual(len(await search.search_web('DBMS',1)),1)
            self.assertEqual(text.call_count,1)


    async def test_old_configuration_cannot_request_removed_backends(self):
        text=Mock()
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':'google,auto,all'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            with self.assertRaisesRegex(ValueError,'No configured DDGS text backend'):
                await search.search_web('DBMS',5)
            text.assert_not_called()

    async def test_registered_explicit_fallback_skips_disabled(self):
        text=Mock(return_value=[{'href':'https://example.org/a'}])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'bing','DDGS_FALLBACK_BACKENDS':'auto,yahoo,google'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(len(await search.search_web('DBMS',1)),1)
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['yahoo'])

    async def test_registered_candidates_no_static_allowlist(self):
        text=Mock(side_effect=[[],[{'href':'https://example.org/a'}]])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'brave','DDGS_FALLBACK_BACKENDS':'duckduckgo,mojeek'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(len(await search.search_web('DBMS',1)),1)
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['brave','duckduckgo'])

    async def test_missing_registry_fails_closed(self):
        text=Mock()
        mods=fake_ddgs(text); mods['ddgs.ddgs']=types.SimpleNamespace()
        with patch.dict(sys.modules,mods),patch.dict(os.environ,{},clear=True):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            with self.assertRaisesRegex(RuntimeError,'Cannot inspect'):
                await search.search_web('DBMS',1)
            text.assert_not_called()

    async def test_defaults_yahoo_then_startpage(self):
        text=Mock(side_effect=[[],[{'href':'https://example.org/a'}]])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{},clear=True):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(len(await search.search_web('DBMS',1,timelimit='w')),1)
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['yahoo','startpage'])
            self.assertTrue(all(c.kwargs['timelimit']=='w' for c in text.call_args_list))

    async def test_partial_primary_and_fallback_deduplicate(self):
        text=Mock(side_effect=[[{'href':'https://example.org/a'}],[{'href':'https://example.org/a'},{'href':'https://example.org/b'}]])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'startpage,brave'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            out=await search.search_web('DBMS',2)
            self.assertEqual([x['url'] for x in out],['https://example.org/a','https://example.org/b'])
            self.assertEqual([x['search_backend'] for x in out],['yahoo','startpage'])

    async def test_empty_fallback_disables_secondary(self):
        text=Mock(return_value=[])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':''}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            self.assertEqual(await search.search_web('DBMS',5),[])
            self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['yahoo'])

    async def test_search_runs_queries_concurrently(self):
        # The barrier proves two blocking DDGS calls were actually in flight.
        barrier=threading.Barrier(2,timeout=2)
        def text(q,**kw):
            barrier.wait()
            return [{'href':'https://example.org/'+q}]
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'','DDGS_TIMEOUT':'5','DDGS_STAGE_TIMEOUT':'15'}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            out=await search.multi_query_search(['alpha','beta'],max_results=1)
            self.assertEqual({r['url'] for r in out},{'https://example.org/alpha','https://example.org/beta'})
    async def test_deadline_returns_completed_searches(self):
        release=threading.Event()
        def text(q,**kw):
            if q=='slow': release.wait(3)
            return [{'href':'https://example.org/'+q}]
        try:
            with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'startpage','DDGS_TIMEOUT':'5','DDGS_STAGE_TIMEOUT':'15'}):
                sys.modules.pop('search',None); search=importlib.import_module('search')
                start=time.monotonic(); out=await search.multi_query_search(['fast','slow'],max_results=1,stage_timeout=.2)
                self.assertLess(time.monotonic()-start,1.5)
                self.assertEqual([r['url'] for r in out],['https://example.org/fast'])
        finally:
            release.set()
    async def test_deadline_preserves_partial_primary(self):
        release=threading.Event()
        def text(q,**kw):
            if kw['backend']=='startpage': release.wait(3)
            return [{'href':'https://example.org/'+kw['backend']}]
        try:
            with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':'startpage','DDGS_TIMEOUT':'5','DDGS_STAGE_TIMEOUT':'15'}):
                sys.modules.pop('search',None); search=importlib.import_module('search')
                out=await search.multi_query_search(['query'],max_results=2,stage_timeout=.2)
                self.assertEqual([r['url'] for r in out],['https://example.org/yahoo'])
        finally:
            release.set()
    async def test_recent_search_does_not_duplicate_rrf_vote(self):
        text=Mock(return_value=[{'href':'https://example.org/a'}])
        with patch.dict(sys.modules,fake_ddgs(text)),patch.dict(os.environ,{'DDGS_BACKEND':'yahoo','DDGS_FALLBACK_BACKENDS':''}):
            sys.modules.pop('search',None); search=importlib.import_module('search')
            with patch.object(search,'fuse_results',wraps=search.fuse_results) as fuse:
                await search.multi_query_search(['query','query'],max_results=1,timelimit='w')
                self.assertEqual(len(fuse.call_args.args[0]),1)
            self.assertEqual(text.call_count,2)

class ProbeTests(unittest.TestCase):
    def probe(self,text):
        sys.modules.pop('search',None)
        sys.modules.pop('probe_search',None)
        return importlib.import_module('probe_search')

    def test_list_registered_engines_without_query(self):
        text=Mock()
        with patch.dict(sys.modules,fake_ddgs(text)), redirect_stdout(io.StringIO()) as out:
            self.probe(text).main(['--list-backends'])
        self.assertIn('Registered text backends: brave, duckduckgo, grokipedia, mojeek, startpage, wikipedia, yahoo',out.getvalue())
        text.assert_not_called()

    def test_probe_rejects_unregistered_before_request(self):
        text=Mock()
        with patch.dict(sys.modules,fake_ddgs(text)), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as exc:
                self.probe(text).main(['RAG','--backends','bing,yahoo'])
        self.assertEqual(exc.exception.code,2)
        self.assertIn('Invalid: bing',err.getvalue())
        text.assert_not_called()

    def test_probe_accepts_registered_and_reports_unique_results(self):
        rows=[{'href':'https://example.org/a'},{'href':'https://example.org/a'},{'href':'https://duckduckgo.com/go/v1/x'}]
        text=Mock(side_effect=[rows,RuntimeError('network')])
        with patch.dict(sys.modules,fake_ddgs(text)), redirect_stdout(io.StringIO()) as out:
            self.probe(text).main(['RAG','--backends','yahoo,startpage','--timeout','20','--max-results','10'])
        self.assertEqual([c.kwargs['backend'] for c in text.call_args_list],['yahoo','startpage'])
        self.assertTrue(all(c.kwargs['max_results']==10 for c in text.call_args_list))
        self.assertIn("'accepted': 1, 'duplicate': 1, 'rejected': 1",out.getvalue())
        self.assertIn('RuntimeError',out.getvalue())
        self.assertIn('actual upstream provider is not independently verified',out.getvalue())

if __name__=='__main__':unittest.main()
