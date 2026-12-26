"""Behavior tests for the 1.3 graph model and lab tools. No network or external datasets."""
import csv,math,tempfile,unittest
from pathlib import Path
import numpy as np
from molsol.common import MODEL_DIR,ROOT,load
from molsol.scenario import ph_scenario,screening_target
from molsol.endpoint_catalog import ENDPOINTS
from molsol.endpoint_math import top_references
from molsol.local_calibration import fit_parameters,read_measurements,LocalCalibration,identity
from molsol.cli import write_csv
from molsol.predict import Predictor
from molsol.assisted import gse,LabPredictor,check_inputs
from rdkit.Chem.MolStandardize import rdMolStandardize
class FormulaTest(unittest.TestCase):
    row=dict(endpoint='intrinsic',logS=-3.,lower90=-4.,upper90=-2.,molar_mass=100.)
    def test_threshold_uses_full_interval(self):
        for mg,label in [(1.,'above'),(10.,'overlaps'),(100.,'overlaps'),(1000.,'overlaps'),(1500.,'below')]:
            self.assertEqual(screening_target(self.row,mg)['interval_vs_target'],label)
        for mg in [None,'NaN','inf',0,-1,True]:
            with self.assertRaises(ValueError):screening_target(self.row,mg)
    def test_scenario_is_not_a_calibrated_interval(self):
        def run(k,p,pk=6.,span=.5):
            return ph_scenario(self.row,kind=k,pka=pk,ph=p,pka_span=span)
        q=run('acid',6.)
        self.assertAlmostEqual(q['ideal_logS'],-3.+math.log10(2.))
        self.assertNotIn('upper90',q)
        self.assertAlmostEqual(run('acid',7.)['ideal_logS'],run('base',5.)['ideal_logS'])
        self.assertLess(run('base',7.)['ideal_logS'],run('base',6.)['ideal_logS'])
        self.assertGreater(q['sensitivity_high']-q['sensitivity_low'],2.)
        self.assertIsNone(run('acid',14.,1.)['ideal_mg_L'])
        for args in [('ampholyte',7.),('acid',-1.),('base',15.),('base',7.,math.inf),('acid',5.,4.,-2.)]:
            with self.assertRaises(ValueError):run(*args)
        with self.assertRaises(ValueError):ph_scenario(dict(self.row,endpoint='auto'),kind='acid',pka=4.,ph=7.)
    def test_lab_liquids_and_scale(self):
        self.assertAlmostEqual(gse(-10.,1.5),-1.)
        self.assertAlmostEqual(gse(125.,1.5),-2.)
        for vals in [(1.,float('nan')),('bad',5.),(-277.,1.)]:
            with self.assertRaises(ValueError):check_inputs(*vals)
    def test_tie_break_is_fixed(self):
        sim=np.array([[.9,.4,.4,.8,.4]])
        allowed=np.array([False,True,True,True,True])
        self.assertEqual(top_references(sim,allowed).tolist(),[[3,1,2]])
    def test_fit_is_invariant_to_order(self):
        x=np.linspace(-5,0,20)
        keys=[str(k) for k in range(len(x))]
        y=x+np.cos(x)
        a=fit_parameters(keys,x,np.ones_like(y),y)
        b=fit_parameters(keys[::-1],x[::-1],np.ones_like(y),y[::-1])
        self.assertEqual(a,b)
        self.assertEqual(a['n_interval'],14)
        self.assertEqual(a['quantile_rank'],14)
        with self.assertRaises(ValueError):fit_parameters(['A']*20,x,x,y)
        with self.assertRaises(ValueError):fit_parameters(keys[:11],x,x,y)
    def test_observations_cannot_be_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'measured.csv'
            for text in ['SMILES,logS\nCCO,-3','SMILES,observed_logS\nCCO,nan',
                         'SMILES,observed_logS,endpoint\nCCO,-3,water','smiles,Smiles,observed_logS\nCCO,CCO,-3']:
                file.write_text(text,encoding='utf8')
                with self.assertRaises(ValueError):read_measurements(file,'buffer')
    def test_tautomer_exclusion(self):
        e=rdMolStandardize.TautomerEnumerator()
        key,taut=identity('CC(C)=O',e)
        self.assertEqual(identity('CC(O)=C',e)[1],taut)
        local=LocalCalibration('auto',[key],[taut],{})
        row=dict(endpoint='auto',model_version='1.3',canonical='CC(O)=C',warnings=[])
        z=local.apply(row)
        self.assertEqual(z['local_status'],'overlap')
        self.assertNotIn('local_logS',z)
        self.assertEqual(row['warnings'],[])

@unittest.skipUnless((MODEL_DIR/'v13/model.json').exists(),'Install graph assets first')
class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Predictor('cpu','1.3')
        cls.reference=load(ROOT/'results/example-1.3.json')
        cls.smiles=cls.reference['auto']['canonical']
        cls.profile=cls.model.profile(cls.smiles)
    def test_endpoint_identity_and_units(self):
        self.assertEqual(tuple(self.profile),ENDPOINTS)
        for ep,z in self.profile.items():
            self.assertEqual(z['endpoint'],ep)
            self.assertEqual(z['model_version'],'1.3')
            self.assertAlmostEqual(z['logS'],self.reference[ep]['logS'],places=3)
            self.assertLess(z['lower90'],z['logS'])
            self.assertGreater(z['upper90'],z['logS'])
            self.assertAlmostEqual(z['mg_L'],10**z['logS']*1000*z['molar_mass'],places=6)
            self.assertAlmostEqual(sum(z['task_weights'].values()),1.)
            self.assertEqual(len(z['neighbors']),3)
            for n in z['neighbors']:
                if ep!='auto':self.assertEqual(n['measurement'],ep)
                else:self.assertIn(n['measurement'],['buffer','solution','water'])
    def test_direct_and_paired_are_recoverable(self):
        r=self.profile['intrinsic']
        w=r['intrinsic_support']
        self.assertAlmostEqual(r['logS'],w*r['intrinsic_direct_logS']+(1-w)*r['intrinsic_transfer_logS'])
        self.assertAlmostEqual(self.model.predict(self.smiles,endpoint='intrinsic')['logS'],r['logS'],places=4)
        with self.assertRaises(ValueError):self.model.predict(self.smiles,endpoint='plasma')
        with self.assertRaises(ValueError):self.model.predict(self.smiles,'compact')
        with self.assertRaises(TypeError):self.model.predict_many(self.smiles)
    def test_status_mixed_batch_and_order(self):
        z=self.model.predict_many(['CCO','CCO.O','CC[O-]','[13CH3]CO','OCC']+['XYZ']*59+['CCO'])
        self.assertEqual(len(z),65)
        self.assertEqual(z[1]['error'],'multiple_fragments')
        self.assertEqual(z[2]['error'],'net_charge')
        self.assertEqual(z[3]['error'],'isotope_or_radical')
        self.assertEqual(z[63]['error'],'invalid_smiles')
        for i in (4,64):self.assertAlmostEqual(z[i]['logS'],z[0]['logS'],places=4)
    def test_lab_and_csv(self):
        r=self.profile['intrinsic']
        a=LabPredictor().estimate(r,mp_c=125.,logp=1.5)
        self.assertAlmostEqual(a['gse_logS'],-2.)
        self.assertEqual(a['calibration_n'],101)
        self.assertTrue(a['assisted_lower90']<a['assisted_logS']<a['assisted_upper90'])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'full.csv'
            write_csv(path,['=cmd'],[dict(r,assisted=a,scenario=ph_scenario(r,kind='acid',pka=4.,ph=4.))])
            with path.open(encoding='utf-8-sig') as f:row=next(csv.DictReader(f))
            self.assertTrue(row['id'].startswith("'"))
            self.assertEqual(row['assisted_calibration_n'],'101')
            self.assertEqual(row['calibration_n'],'112')
            self.assertAlmostEqual(float(row['delta_logS']),math.log10(2))
            self.assertEqual(float(row['gse_logS']),-2.)
            with self.assertRaises(FileExistsError):write_csv(path,['a'],[r])
    def test_user_reference_fit_rejects_overlaps(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'measure.csv'
            path.write_text('SMILES,observed_logS\n'+''.join(v['smiles']+',-3\n' for v in self.model.endpoint_model.model.rows[:12]),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'重合'):LocalCalibration.from_csv(path,self.model,'auto')

if __name__=='__main__':unittest.main()
