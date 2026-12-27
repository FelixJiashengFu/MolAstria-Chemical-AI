"""Public 1.4 regression tests shared by the Python and Windows portable distributions."""
import csv
from pathlib import Path
import json
import math
import tempfile
import unittest

import numpy as np

from molsol.common import MODEL_DIR, ROOT, load
from molsol.endpoint_catalog import ENDPOINTS14
from molsol.cli import write_csv
from molsol.local_calibration import LocalCalibration
from molsol.predict import Predictor
from molsol.readouts14 import calibrated_prob
from molsol.screen_math import LOW, HIGH, GRID, protocol_mask, quantile
from molsol.temperature import check_temperatures, check_pair, offset, paired_estimate


class ScientificContracts(unittest.TestCase):
    def test_report_range_uses_molecular_mass(self):
        masks = protocol_mask([40., 175., 200., 500.])
        self.assertEqual(masks.tolist(), [[True, False, False], [True, True, False],
                                          [True, True, True], [True, True, True]])

    def test_ordered_calibration_preserves_nesting(self):
        z = np.sort(np.random.default_rng(132).normal(size=(300, 3)), axis=1)[:, ::-1]
        p = calibrated_prob(z, {'slope':.6, 'offsets':[.1, 0., -.01]})
        self.assertTrue(np.all((p > 0) & (p < 1)))
        self.assertTrue(np.all(np.diff(p, axis=1) <= 0))

    def test_response_distribution_at_both_limits(self):
        mass = np.zeros((3, len(GRID)))
        mass[0, 0] = mass[1, -1] = 1.
        mass[2, 20] = 1.
        q = np.array([quantile(mass, f) for f in [.05,.50,.95]])
        self.assertTrue(np.all(q[:, 0] == LOW))
        self.assertTrue(np.all(q[:, 1] == HIGH))
        self.assertTrue(np.all(np.diff(q, axis=0) >= 0))
        self.assertAlmostEqual(q[1, 2], (LOW+HIGH)/2)

    def test_thermodynamic_coordinates(self):
        self.assertAlmostEqual(float(offset(1.2, 318.15, 298.15, 0.)), 1200.*(1/298.15-1/318.15))
        y = paired_estimate(np.array([298.15, 308.15, 318.15]), 298.15, -3., 318.15, -2., 1., 1.)
        self.assertAlmostEqual(y[0], -3.)
        self.assertAlmostEqual(y[-1], -2.)
        self.assertGreater(y[1], -2.5)
        self.assertLess(y[1], -2.)

    def test_reject_unobservable_or_incomplete_inputs(self):
        for t in [[], [float('nan')], [9.99], [60.01], [True], [25.]*102]:
            with self.assertRaises(ValueError):check_temperatures(t)
        with self.assertRaises(ValueError):check_temperatures([25.], 35.)
        for pair in [(25., None, 40., -4.),(25., -1., 31., -2.),(25., -2., None, -3.),(25., -2., 40., float('inf'))]:
            with self.assertRaises(ValueError):check_pair(*pair)


@unittest.skipUnless((MODEL_DIR/'v14/model.json').is_file(), 'Install the 1.4 package with weights')
class RevisionModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Predictor.latest(device='cpu')
        cls.example = load(ROOT/'results/example-1.4.json')
        cls.smiles = cls.example['auto']['input']
        cls.profile = cls.model.predict_profiles([cls.smiles], ENDPOINTS14+('screen74',))[0]

    def test_replay_saved_example(self):
        self.assertEqual(self.model.version, '1.4')
        self.assertEqual(set(self.model.profile(self.smiles)), set(ENDPOINTS14))
        self.assertEqual(self.model.meta['n_structures'], 55368)
        for key in ENDPOINTS14:
            r = self.profile[key]
            self.assertEqual(r['endpoint'], key)
            self.assertEqual(r['model_version'], '1.4')
            self.assertAlmostEqual(r['logS'], self.example[key]['logS'], delta=.002)
            self.assertLess(r['lower90'], r['logS'])
            self.assertGreater(r['upper90'], r['logS'])
            self.assertAlmostEqual(r['mg_L'], 10.**r['logS']*1000*r['molar_mass'])
            self.assertEqual(len(r['neighbors']), 3)
            self.assertAlmostEqual(sum(r['task_weights'].values()), 1., places=5)
        self.assertTrue(all(n['measurement']=='solution' for n in self.profile['literature']['neighbors']))
        self.assertAlmostEqual(self.profile['screen74']['p_ge_10_mg_L'],
                               self.example['screen74']['p_ge_10_mg_L'], delta=.0003)
        json.dumps(self.profile, allow_nan=False)

    def test_screen_output_is_separate(self):
        s = self.model.screen74(self.smiles)
        self.assertNotIn('logS', s)
        self.assertNotIn('mg_L', s)
        self.assertEqual(s['assay_id'], 1996)
        self.assertEqual((s['probability_n'], s['calibration_n']), (2900, 2594))
        self.assertIsNone(s['p_ge_30_mg_L'])
        self.assertGreaterEqual(s['p_ge_1_mg_L'], s['p_ge_10_mg_L'])
        self.assertLessEqual(s['clipped_upper90_uM'], 140.)
        self.assertGreaterEqual(s['clipped_lower90_uM'], 3.)
        self.assertTrue(s['q_lower90'] <= s['q'] <= s['q_upper90'])
        self.assertAlmostEqual(s['p_ge_10_mg_L'], self.profile['screen74']['p_ge_10_mg_L'], places=5)
        for v in s['thresholds']:
            if v['applicable']:
                self.assertGreaterEqual(v['diagnostic_n'], v['diagnostic_positive'])
            else:
                self.assertIsNone(v['diagnostic_n'])
                self.assertIsNone(v['p_ge'])

    def test_domain_and_row_alignment(self):
        batch = self.model.predict_many(['CCO', 'CCO.O', 'CC#N', 'CC[O-]', 'bad', self.smiles], endpoint='screen74')
        self.assertEqual([r.get('error') for r in batch],
                         ['screen_no_nitrogen','multiple_fragments',None,'net_charge','invalid_smiles',None])
        self.assertIsNone(batch[2]['p_ge_10_mg_L'])
        self.assertTrue(batch[-1]['p_ge_10_mg_L'] > 0)
        self.assertNotIn('error', self.model.predict('CCO'))
        with self.assertRaises(ValueError):self.model.predict_profiles(['CCO'], ('water','water'))
        self.assertEqual(self.model.predict_many([]), [])

    def test_training_identity_and_local_exclusion(self):
        smi = 'NC(CS(=O)O)C(=O)O'
        scr = self.model.screen74(smi)
        self.assertTrue(scr['in_endpoint_fit'] and scr['in_training'])
        self.assertAlmostEqual(scr['max_tanimoto'], 1.)
        self.assertTrue(self.model.predict(smi, endpoint='buffer')['in_training'])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'calibration.csv'
            f.write_text('SMILES,observed_logS\n'+(smi+',-1.5\n')*12,encoding='utf8')
            with self.assertRaisesRegex(ValueError, '重合'):
                LocalCalibration.from_csv(f,self.model,'literature')
            with self.assertRaises(ValueError):
                LocalCalibration.from_csv(f,self.model,'screen74')

    def test_reference_modes_and_errors(self):
        curve = self.model.temperature(self.smiles,[10,25,37,60])
        self.assertEqual(curve['reference_kind'],'estimated_water')
        self.assertAlmostEqual(curve['points'][1]['logS'],self.profile['water']['logS'], places=4)
        self.assertEqual(curve['calibration_n'],14)
        one = self.model.temperature(self.smiles,[40.,25.],reference_logs=-2.)
        self.assertEqual(one['points'][1]['delta_logS'],0.)
        self.assertTrue(one['points'][1]['anchor_supplied'])
        both = self.model.temperature(self.smiles,[10.,25.,37.,45.,60.],reference_logs=-2.,
                                     second_c=45.,second_logs=-1.5)
        self.assertEqual([p['method'] for p in both['points']],
                         ['extrapolation','anchor','interpolation','anchor','extrapolation'])
        self.assertAlmostEqual(both['points'][3]['logS'],-1.5)
        self.assertLess(both['points'][2]['upper90']-both['points'][2]['lower90'],
                        one['points'][0]['upper90']-one['points'][0]['lower90'])
        self.assertEqual(self.model.temperature('CCO.O',[25.])['error'],'multiple_fragments')
        with self.assertRaises(ValueError):self.model.temperature_many(['CCO','CCN'],[25],reference_logs=-1.)
        json.dumps(both,allow_nan=False)

    def test_two_csv_contracts(self):
        with tempfile.TemporaryDirectory() as d:
            s = Path(d)/'screen.csv'
            t = Path(d)/'temp.csv'
            write_csv(s,['=BAD'],[self.profile['screen74']])
            with s.open(encoding='utf-8-sig') as f:row=next(csv.DictReader(f))
            self.assertEqual(row['p_ge_30_mg_L'],'')
            self.assertTrue(row['id'].startswith("'"))
            write_csv(t,[1,2],self.model.temperature_many(['CCO','CCO.O'],[10.,37.,60.]))
            with t.open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
            self.assertEqual(len(data),4)
            self.assertEqual(data[-1]['error'],'multiple_fragments')
            self.assertEqual(float(data[1]['temperature_C']),37.)
            with self.assertRaises(FileExistsError):write_csv(s,[1],[self.profile['screen74']])
            with self.assertRaises(ValueError):write_csv(t,[1,2],[self.profile['screen74'],self.profile['auto']])

    def test_version_rollback_keeps_intrinsic_transfer(self):
        previous=Predictor('cpu','1.3')
        old=previous.profile(self.smiles)
        self.assertEqual(len(old),5)
        for k in ('water','intrinsic'):
            for v in ('logS','lower90','upper90'):
                self.assertAlmostEqual(old[k][v], self.profile[k][v], places=5)
        self.assertAlmostEqual(old['auto']['logS'], self.profile['auto']['parent_logS'], places=5)
        with self.assertRaises(ValueError):previous.screen74(self.smiles)
        with self.assertRaises(ValueError):previous.temperature(self.smiles,[25.])


if __name__=='__main__':
    unittest.main()
