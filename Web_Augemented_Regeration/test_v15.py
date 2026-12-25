import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import replay_v15 as r


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = r.make_snapshot('Python release', ['Python version'], [
            {'id':1,'title':'Docs','url':'https://example.com/a','content':'Python release information.'},
            {'id':2,'title':'Blog','url':'https://example.org/b','content':'The newest version is described here.'},
            {'id':3,'title':'Store','url':'https://example.net/c','content':'Python merchandise.'}])

    def selector(self, **kw):
        mode = os.environ['WEB_RERANKER']
        ids = [1,3] if mode == 'off' else [1,2]
        return [{**s,'evidence_backend':'bm25' if mode=='off' else 'bge',
                 'passages':[{'id':f'{s["id"]}:1','text':s['content']}]} for s in kw['sources'] if s['id'] in ids]

    def experiment(self):
        return r.compare(self.snapshot, selector=self.selector)

    def test_formula_cells(self):
        self.assertEqual(r.safe_cell(" =1+1"), "' =1+1")
        self.assertEqual(r.safe_cell("Normal text"), "Normal text")

    def test_query_dedup(self):
        self.assertEqual(r.queries_for('Python release',['python  release','Python version']), ['Python release','Python version'])

    def test_empty_snapshot(self):
        with self.assertRaises(ValueError): r.make_snapshot('q',[],[])

    def test_duplicate_source(self):
        sources = self.snapshot['payload']['sources']
        with self.assertRaises(ValueError): r.make_snapshot('q',[],[sources[0],sources[0]])

    def test_tamper(self):
        self.snapshot['payload']['sources'][0]['content'] += ' tampered'
        with self.assertRaises(ValueError): r.compare(self.snapshot, selector=self.selector)

    def test_same_inputs_and_restore_env(self):
        inputs=[]
        def selector(**kw):
            inputs.append(r.digest(kw))
            return self.selector(**kw)
        with patch.dict(os.environ,{'WEB_RERANKER':'original'}):
            r.compare(self.snapshot,selector=selector)
            self.assertEqual(os.environ['WEB_RERANKER'],'original')
        self.assertEqual(inputs[0],inputs[1])

    def test_fallback_rejected(self):
        def selector(**kw):
            rows=self.selector(**kw)
            for row in rows: row['evidence_backend']='bm25'
            return rows
        with self.assertRaises(RuntimeError): r.compare(self.snapshot,selector=selector)

    def test_altered_passage_rejected(self):
        def selector(**kw):
            rows=self.selector(**kw)
            rows[0]['passages'][0]['text']='Invented evidence'
            return rows
        with self.assertRaises(ValueError): r.compare(self.snapshot,selector=selector)

    def test_review_and_metrics(self):
        exp=self.experiment()
        grades={'1:1':2,'2:1':1,'3:1':0}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'review.csv'
            r.write_review(exp,p)
            with p.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),3)
            self.assertNotIn('backend',rows[0])
            for row in rows: row['grade']=str(grades[row['passage_id']])
            with p.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=r.FIELDS);w.writeheader();w.writerows(rows)
            result=r.metrics(exp,r.read_grades(exp,p))
        self.assertEqual(result['methods']['bm25']['precision_selected'],.5)
        self.assertEqual(result['methods']['hybrid']['precision_selected'],1.)
        self.assertEqual(result['hybrid_minus_bm25']['pooled_recall'],.5)
        self.assertEqual(result['relevant_only_hybrid'],['2:1'])

    def test_incomplete_review_rejected(self):
        exp=self.experiment()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'review.csv';r.write_review(exp,p)
            with self.assertRaises(ValueError):r.read_grades(exp,p)

    def test_no_relevant_pool(self):
        result=r.metrics(self.experiment(),{'1:1':0,'2:1':0,'3:1':0})
        self.assertIsNone(result['methods']['bm25']['pooled_recall'])
        self.assertEqual(result['methods']['hybrid']['precision_selected'],0)

    def test_actual_selector_mocked_bge(self):
        import evidence
        def scores(pairs): return [.99 if 'newest' in p else .1 for q,p in pairs]
        with patch.object(evidence,'score_pairs',side_effect=scores):
            exp=r.compare(self.snapshot,top_k=1,max_per_source=1)
        self.assertEqual(exp['payload']['runs']['bm25']['backend'],'bm25')
        self.assertEqual(exp['payload']['runs']['hybrid']['backend'],'bge')
        self.assertEqual(exp['payload']['runs']['hybrid']['selected_ids'],['2:1'])


if __name__=='__main__': unittest.main()
