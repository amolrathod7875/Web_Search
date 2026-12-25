import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import benchmark_v14 as b
import evaluation as ev

class V14Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.dir=Path(self.tmp.name)
        self.cases,self.digest=ev.load_dataset(b.HOLDOUT)
        self.rows=[{**c,'answer':'Answer [1]','retrieved_at':'2026-12-25T00:00:00+00:00',
                   'status':'PASS','verified':True,'actual_route':'web','elapsed_seconds':1.,
                   'citation_integrity':{'valid':True,'cited_urls':['https://example.org']},'issues':[]}
                  for c in self.cases[:2]]
        self.manifest={'type':'manifest','version':'test','dataset_sha256':self.digest,'selected_ids':[r['id'] for r in self.rows], 'rounds':2,'timeout':300}

    def compare(self,a=None,b_scores=None):
        return b.compare_runs(self.manifest,self.rows,self.manifest,self.rows,a,b_scores)

    def test_holdout(self):
        dev,_=ev.load_dataset()
        self.assertEqual(len(self.cases),30)
        self.assertFalse({r['question'] for r in self.cases}&{r['question'] for r in dev})
        self.assertTrue(all(r['criteria'] and r['reference_hints'] for r in self.cases))

    def test_unreviewed_not_accuracy(self):
        result=self.compare()
        self.assertIsNone(result['overall']['scores']['correctness']['delta_pp'])
        self.assertEqual(result['overall']['scores']['correctness']['paired_reviewed'],0)
        self.assertTrue(any('incomplete' in w for w in result['warnings']))

    def test_paired_scores(self):
        x,y=[r['id'] for r in self.rows]
        result=self.compare({x:{'correctness':0},y:{'correctness':2}},{x:{'correctness':2}})
        score=result['overall']['scores']['correctness']
        self.assertEqual((score['paired_reviewed'],score['eligible'],score['delta_pp']), (1,2,100))

    def test_count_pair_denominators(self):
        x,y=[r['id'] for r in self.rows]
        result=self.compare({x:{'factual_claims':4,'supported_claims':3},y:{'factual_claims':20,'supported_claims':0}},
                            {x:{'factual_claims':5,'supported_claims':5}})
        count=result['overall']['counts']['unsupported_claim_rate']
        self.assertEqual((count['a']['percent'],count['b']['percent'],count['delta_pp']), (25,0,-25))

    def test_mismatch(self):
        with self.assertRaisesRegex(ValueError,'identical'):
            b.compare_runs(self.manifest,self.rows,{**self.manifest,'dataset_sha256':'other'},self.rows)

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError,'incomplete'):
            b.compare_runs(self.manifest,self.rows,self.manifest,self.rows[:1])

    def test_changed_question(self):
        changed=[{**self.rows[0],'question':'different'},self.rows[1]]
        with self.assertRaisesRegex(ValueError,'Case mismatch'):
            b.compare_runs(self.manifest,self.rows,self.manifest,changed)

    def test_review_binding(self):
        run=self.dir/'run.jsonl'; review=self.dir/'review.csv'
        ev.append_json(run,self.manifest)
        for r in self.rows: ev.append_json(run,r)
        ev.make_review(run,review)
        self.assertEqual(b.bound_scores(review,self.rows),{r['id']:{} for r in self.rows})
        with review.open(newline='') as f:
            reader=csv.DictReader(f); fields=reader.fieldnames; data=list(reader)
        data[0]['answer']='Different answer'
        with review.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(data)
        with self.assertRaisesRegex(ValueError,'does not match'):
            b.bound_scores(review,self.rows)

    def test_bootstrap(self):
        ids=list(range(12)); a={i:{'correctness':0} for i in ids}; c={i:{'correctness':2} for i in ids}
        self.assertEqual(b.paired_score(ids,a,c,'correctness')['bootstrap_95_pp'],[100,100])

    def test_external_not_verified(self):
        template=self.dir/'external.json'; run=self.dir/'external.jsonl'
        args=argparse.Namespace(dataset=b.HOLDOUT,category=None,limit=2,output=template,system='External')
        b.external_template(args)
        data=json.loads(template.read_text())
        for c in data['cases']:
            c.update(answer='External answer',captured_at='2026-12-25T09:00:00+05:30',sources=['https://example.org'])
        template.write_text(json.dumps(data))
        b.import_external(argparse.Namespace(dataset=b.HOLDOUT,input=template,output=run))
        m,r=ev.read_run(run)
        self.assertEqual(m['kind'],'external'); self.assertFalse(r[0]['verified'])
        self.assertIsNone(b.compare_runs(self.manifest,self.rows,m,r)['operational']['b'])

    def test_external_blank_rejected(self):
        template=self.dir/'external.json'; run=self.dir/'external.jsonl'
        b.external_template(argparse.Namespace(dataset=b.HOLDOUT,category=None,limit=1,output=template,system='External'))
        with self.assertRaisesRegex(ValueError,'Missing external answer'):
            b.import_external(argparse.Namespace(dataset=b.HOLDOUT,input=template,output=run))
        self.assertFalse(run.exists())

    def test_fingerprint_excludes_secret(self):
        with patch.dict('os.environ',{'GROQ_API_KEY':'secret-value','WEB_RERANKER':'off'}):
            f=b.fingerprint(self.dir)
        self.assertNotIn('secret-value',json.dumps(f));self.assertEqual(f['settings']['WEB_RERANKER'],'off')

if __name__=='__main__': unittest.main()
