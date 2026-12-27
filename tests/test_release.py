"""Offline regression tests. Asset-dependent tests run when the model is installed."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from molsol.common import ROOT, MODEL_DIR
from molsol.cli import write_csv
from molsol.predict import Predictor
from download_model import inspect_files

class ReleaseTest(unittest.TestCase):
    def test_public_revision_and_graph_inventory(self):
        from download_model import REVISION, model_manifest
        self.assertEqual(REVISION,'v1.4.0')
        files=model_manifest()
        self.assertEqual(len(files),91)
        self.assertEqual(sum(k.startswith('v14/') for k in files),19)
        inv=json.loads((ROOT/'docs/parameters/inventory.json').read_text('utf8'))
        self.assertEqual(inv['revision'],REVISION)
        self.assertEqual(inv['asset_bytes'],sum(v['size'] for v in files.values()))
        self.assertEqual(inv['graph_1_4']['screen_parameters'],8194140)
        self.assertEqual(len(inv['neural_modules']['screen_1.4_point']['files']),13)
        route=inv['neural_modules']['graph_1.3_call']
        self.assertEqual(len(route['files']),16)
        self.assertEqual(route['parameters'],19276355)
        self.assertEqual(sum(inv['checkpoints'][f]['parameter'] for f in route['files'] if f.startswith('v13/')),10562115)
        self.assertEqual(inv['tree_files']['v13/assisted.cbm']['trees'],923)

    def test_reference_sets_and_statistics(self):
        files=json.loads((ROOT/'model-files.json').read_text('utf-8'))
        self.assertEqual(len(files),72)
        self.assertEqual(sum(k.startswith('v13/') for k in files),29)
        self.assertEqual(sum(k.startswith('v12/') for k in files),9)
        s=json.loads((ROOT/'results/paired.json').read_text('utf-8'))
        self.assertEqual([s[k]['n'] for k in ('recent','recent_novel','az','water','epa_test')],[1718,1674,1582,53,605])
        for k,v in s.items():
            self.assertAlmostEqual(v['change'],v['v12']['mae']-v['v11']['mae'])
            self.assertAlmostEqual(v['relative_drop'],-v['change']/v['v11']['mae'])
        self.assertLess(s['recent']['scaffold_ci']['hi'],0)
        self.assertGreater(s['aq_cbio']['scaffold_ci']['lo'],0)
        self.assertGreater(s['epa_test']['scaffold_ci']['hi'],0)
    def test_intervals_by_group(self):
        import numpy as np
        from enhanced.engine import compact_meta,quantile_for
        c={'legacy':{'selected':2.1},'transfer':{'selected':1.9}}
        np.testing.assert_allclose(quantile_for(np.array([-0.1,0.,1.]),c),[2.1,1.9,1.9])
        old={'weights':{'a':.1,'b':.2,'c':.3,'d':.4}}
        new=compact_meta(old)['weights']
        self.assertEqual(list(new),['a','b','c'])
        self.assertAlmostEqual(sum(new.values()),1.)
        self.assertEqual(len(old['weights']),4)
    def test_csv_neighbors_and_nonoverwrite(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'result.csv'
            row=dict(input='CCO',neighbors=[dict(source='ChEMBL 37',line=3,activity_ids='3|4',pH=7.4,assays='assay')])
            write_csv(f,['=example'],[row])
            with f.open(encoding='utf-8-sig') as fp: data=next(csv.DictReader(fp))
            self.assertTrue(data['id'].startswith("'"))
            self.assertEqual(data['nearest_activity_ids'],'3|4')
            self.assertEqual(data['nearest_line'],'')
            with self.assertRaises(FileExistsError):write_csv(f,['example'],[row])
    def test_bounded_context_on_hybrid_mps(self):
        host=Predictor.__new__(Predictor)
        host.device,host.tabicl_device='mps','cpu'
        host._resources={}
        with mock.patch('bounded.bound_cpu') as bound:
            for key in ('context','enhanced_tabicl','v12_tabicl'):
                item=object()
                host.cached(key,lambda:(item,None))
                host.cached(key,lambda:self.fail('context should be cached'))
                bound.assert_called_with(item)
            self.assertEqual(bound.call_count,3)
    @unittest.skipUnless((MODEL_DIR/'v12/model.json').exists(),'download the inference bundle first')
    def test_installed_versions(self):
        self.assertEqual(inspect_files(),[])
        for v,expect in [(False,'1.0'),('1.1','1.1'),(True,'1.2')]:
            model=Predictor(device='cpu',continuation=v)
            self.assertEqual(model.version,expect)
            self.assertEqual(model.predict('CCO.O')['error'],'multiple_fragments')
            if expect!='1.2':
                with self.assertRaises(ValueError):model.predict('CCO','compact')
            else:self.assertEqual(len(model.ext.keys),15724)
    @unittest.skipUnless((MODEL_DIR/'v12/model.json').exists(),'download the inference bundle first')
    def test_mps_keeps_extended_context_on_cpu(self):
        with mock.patch('molsol.predict.resolve_device',return_value=('mps','cpu')):
            model=Predictor(device='mps')
        self.assertEqual(model.ext.parent.device,'mps')
        self.assertEqual(model.tabicl_device,'cpu')
        self.assertEqual(model.ext.context_device,'cpu')

if __name__=='__main__':
    unittest.main()
