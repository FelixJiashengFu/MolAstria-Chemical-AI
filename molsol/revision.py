"""Version 1.4. Conventional logS estimates, a separate assay screen and water temperature curves."""
import hashlib

import numpy as np

from .adaptive import EndpointPredictor as Parent
from .chemistry import NAMES, parse
from .common import MODEL_DIR
from .endpoint_catalog import ENDPOINTS14, LABELS
from .endpoint_kernel import packed_vectors, similarity
from .readouts14 import CHANGED, MASS, Readouts, calibrated_prob, assay_interval, load_arrays
from .screen_math import TARGETS, protocol_mask
from .temperature import check_pair, check_temperatures, temperature_curve


class EndpointPredictor(Parent):
    version = '1.4'
    available = ENDPOINTS14

    def __init__(self, device='auto'):
        path = MODEL_DIR/'v14'
        if not (path/'model.json').is_file():
            raise FileNotFoundError('Missing the 1.4 model. Open the extracted 1.4 package or select --version 1.3.')
        super().__init__(device)
        self.extension = Readouts(self.model, path)
        self.model.meta['risk'].update(self.extension.meta['risk'])
        bank = load_arrays(path/'screen-support.npz')
        self.screen_keys = set(bank['keys'].astype(str).tolist())
        self.screen_scaffolds = set(bank['scaffolds'].tolist())
        self.screen_cid = bank['cid']
        self.screen_packed = bank['packed']
        self.screen_refs = None
        if not (len(self.screen_keys) == len(self.screen_packed) == len(self.screen_cid)
                == self.extension.meta['screen_fit']):
            raise ValueError('Screen reference count mismatch')
        self.model.seen.update(self.screen_keys)
        if len(self.model.seen) != self.extension.meta['n_structures']:
            raise ValueError('Inconsistent 1.4 training identity inventory')
        temp = load_arrays(path/'thermal-fit.npz')
        self.temp_keys = set(temp['fit_keys'].tolist())
        if self.extension.meta['thermal']['method'] != 'median':
            raise ValueError('Unsupported water temperature model')

    def revision_readouts(self, x, b, h, parts, scaffolds, ends, keys, canonical, inputs):
        if not set(ends).intersection((*CHANGED, 'screen74')):
            return {}
        engine = self.extension
        p = engine.project(x, b, h)
        out = engine.legacy(parts, scaffolds, p, ends)
        if 'screen74' in ends:
            out['screen74'] = self.screen_output(x, b, p, scaffolds, keys, canonical, inputs)
        return out

    def screen_output(self, x, b, projection, scaffolds, keys, canonical, inputs):
        m = self.extension.meta
        spec = m['screen']
        cal = m['calibration']
        scores = self.extension.assay(x, projection)
        prob = calibrated_prob(scores['logits'], cal['probability'])
        lo, hi = assay_interval(scores, cal['interval'])
        mw = x[:, MASS].astype(float)
        mask = protocol_mask(mw)
        if self.screen_refs is None:
            self.screen_refs = packed_vectors(self.screen_packed)
        similarities = similarity(b, self.screen_refs)
        rows = []
        for i, key in enumerate(keys):
            row = dict(input=inputs[i], canonical=canonical[i], model_version=self.version,
                       mode='graph', endpoint='screen74', endpoint_label=LABELS['screen74'],
                       device=self.device, molar_mass=float(mw[i]))
            if x[i, NAMES.index('nN')] < 1:
                row.update(error='screen_no_nitrogen',
                           message='该检测方案仅评估含氮分子。可选择常规水相或其他适用终点。')
                rows.append(row)
                continue
            nearest = int(np.argmax(similarities[i]))
            sim = float(similarities[i, nearest])
            scaffold = scaffolds[i]
            member = hashlib.sha256(scaffold.encode()).hexdigest().encode() in self.screen_scaffolds
            warnings = []
            if key in self.model.seen:
                warnings.append('训练数据含相同连接结构，不可作为独立验证。')
            if sim < .30 or not member:
                warnings.append('筛选拟合集中缺少相同骨架或相近结构，请优先实测。')
            a, z = spec['mw_01_99']
            if not a <= mw[i] <= z:
                warnings.append('分子量位于该筛选训练集中央 98% 范围之外。')
            if scores['disagreement'][i] >= .20:
                warnings.append('两组模型的 10 mg/L 达标概率相差至少 20 个百分点。')
            if not mask[i].all():
                warnings.append('超出实验报告范围的目标未给出概率。')
            warnings.extend([
                '此结果限于 AID 1996 的 PBS pH 7.4、2% DMSO 筛选条件，不能代替平衡溶解度。',
                'Q 是将浓度限制在 3–140 µmol/L 后取常用对数的读数。跨实验方案的区间覆盖率可能降低。'])
            outcomes = []
            for j, t in enumerate(TARGETS):
                valid = bool(mask[i, j])
                value = float(prob[i, j]) if valid else None
                bucket = min(9, int(value*10)) if valid else None
                ref = cal['diagnostics'][j][bucket] if valid else None
                outcomes.append(dict(mg_L=t, uM=float(1000.*t/mw[i]), applicable=valid, p_ge=value,
                                     bin_lower=bucket/10 if valid else None, bin_upper=(bucket+1)/10 if valid else None,
                                     diagnostic_n=ref['n'] if valid else None,
                                     diagnostic_positive=ref['positives'] if valid else None))
                row[f'p_ge_{int(t)}_mg_L'] = value
            point = float(scores['point'][i])
            def as_um(q):
                return max(3., min(140., 10.**float(q)))
            row.update(assay_id=1996, medium=spec['medium'], nominal_dose_uM=200., thresholds=outcomes,
                       response_index=spec['response'], q=point, q_lower90=float(lo[i]), q_upper90=float(hi[i]),
                       clipped_uM=as_um(point), clipped_lower90_uM=as_um(lo[i]), clipped_upper90_uM=as_um(hi[i]),
                       protocol_ceiling_mg_L=float(.15*mw[i]), calibration_n=cal['interval']['n'],
                       probability_n=cal['probability']['n'], in_training=key in self.model.seen,
                       in_endpoint_fit=key in self.screen_keys, known_scaffold=member, scaffold=scaffold,
                       max_tanimoto=sim, nearest_pubchem_cid=int(self.screen_cid[nearest]),
                       probability_disagreement=float(scores['disagreement'][i]), warnings=warnings)
            rows.append(row)
        return rows

    def temperatures(self, water, temperatures, *, reference_c=25., reference_logs=None,
                     second_c=None, second_logs=None):
        """A 1.4 water row can be reused for interactive updates without re-encoding the molecule."""
        if water.get('model_version') != '1.4' or water.get('endpoint') != 'water':
            raise ValueError('Use the 1.4 water endpoint for temperature curves.')
        cfg = self.extension.meta['thermal']
        result = temperature_curve(water, cfg['intercept'], cfg, temperatures, reference_c,
                                   reference_logs, second_c, second_logs)
        if 'error' not in result:
            key = parse(water['canonical'])[2]
            result['in_temperature_fit'] = key in self.temp_keys
            if result['in_temperature_fit']:
                result['warnings'].append('该分子连接结构参与过温度趋势拟合。')
            result['device'] = self.device
        return result

    def temperature_many(self, smiles, temperatures, *, reference_c=25., reference_logs=None,
                         second_c=None, second_logs=None):
        values, ref, obs = check_temperatures(temperatures, reference_c, reference_logs)
        check_pair(ref, obs, second_c, second_logs)
        if isinstance(smiles, str):
            raise TypeError('Use an iterable of SMILES, or call temperature for one molecule.')
        items = list(smiles)
        if obs is not None and len(items) != 1:
            raise ValueError('A measured reference must be paired with a single molecule.')
        return [self.temperatures(r, values, reference_c=ref, reference_logs=obs,
                                  second_c=second_c, second_logs=second_logs)
                for r in self.predict_many(items, 'water')]
