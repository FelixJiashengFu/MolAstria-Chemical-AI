"""Numerical core of the offline 1.4 model. Also used by the calibration and audit code."""
from __future__ import annotations
import numpy as np

from .common import load, sha256
from .chemistry import NAMES
from .endpoint_nets import transform, TASKS
from .endpoint_kernel import features_for_trees, graph_scores
from .endpoint_math import component_predictions, top_references
from .screen_math import LOW, HIGH, predictions, logistic, quantile
from .transfer14 import phenotype, gram, tree_scores

CHANGED = ('auto', 'literature', 'buffer', 'kinetic')
INDEX = {'literature': 1, 'buffer': 2, 'kinetic': 4}
MASS = NAMES.index('MolWt')


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def calibrated_prob(logits, calibration):
    """A positive slope and ordered offsets preserve nesting of the three threshold events."""
    return logistic(calibration['slope']*logits+np.asarray(calibration['offsets']))


def assay_interval(score, calibration):
    adjustment = calibration['adjustment']
    lower = np.maximum(LOW, np.minimum(score['point'], score['low']-adjustment))
    upper = np.minimum(HIGH, np.maximum(score['point'], score['high']+adjustment))
    return lower, upper


def interval_features(feat, endpoint, mix):
    if endpoint == 'auto':
        return np.where(mix[:, 0] >= .5, 'legacy',
                        np.where(feat[:, 3] > .55, 'medicinal_sparse', 'medicinal_close'))
    return np.where(feat[:, 3] > .55, 'sparse', 'supported')


def scale_for(features, coeff):
    return np.clip(features@np.asarray(coeff), .18, 2.8)


def intervals(features, mix, end, settings):
    scale = scale_for(features, settings['scales'][end])
    labels = interval_features(features, end, mix)
    table = settings['quantiles'][end]
    groups = np.array([v if v in table else 'pooled' for v in labels])
    q = np.array([table[g]['q'] for g in groups])
    n = np.array([table[g]['n'] for g in groups])
    return scale, q*scale, groups, n


class Readouts:
    """The foundation representation and the v1.3 reference bank are shared by both revisions."""

    def __init__(self, parent, path, settings=None):
        self.base = parent
        self.path = path
        self.meta = settings if settings is not None else load(path/'model.json')
        m = self.meta
        if m.get('version') != '1.4' or m['parent_norm'] != parent.meta['sha256']['norm.npz']:
            raise ValueError('Incompatible parent model for MolAstria 1.4')
        if m['parent_bank'] != parent.meta['sha256']['bank.npz'] or m['features'] != NAMES:
            raise ValueError('Reference bank or descriptor mismatch')
        if settings is None:
            if set(m['quantiles']) != set(CHANGED) or not m['calibration']['interval']['n']:
                raise ValueError('Missing 1.4 calibration')
            for name, expected in m['sha256'].items():
                f = path/name
                if f.name != name or not f.is_file() or f.is_symlink() or sha256(f) != expected:
                    raise ValueError('Missing or damaged 1.4 asset: '+name)
        self.single = [load_arrays(path/(tag+'.npz')) for tag in m['assay_only']]
        self.continued = [load_arrays(path/(tag+'.npz')) for tag in m['continued']]
        self.tree = load_arrays(path/'boost-center.npz')
        self.route = load_arrays(path/'route.npz')
        self.bridge = load_arrays(path/'bridge.npz')
        for end, task in INDEX.items():
            mask = parent.bank['task'] == task
            if int(mask.sum()) != len(self.bridge[end]):
                raise ValueError('Incompatible transfer rows for '+end)
            if end == 'literature':
                parent.masks[end] = mask
                parent.keys[end] = {parent.rows[j]['key'] for j in np.flatnonzero(mask)}
                parent.scaffolds[end] = {parent.rows[j]['scaffold'] for j in np.flatnonzero(mask)}

    def project(self, x, b, h):
        features = transform(x, b, h, self.base.stats)
        d, g, _, prior = features
        pc = graph_scores(g, self.base.pca)
        trees = features_for_trees(d, b, pc, self.base.selected)
        only = predictions(features, x[:, MASS], self.single)
        return dict(features=features, d=d, pc=pc, trees=trees, prior=prior,
                    only=only, v=phenotype(only, x))

    def assay(self, x, projection):
        cfg = self.meta['screen']
        only = projection['only']
        shared = predictions(projection['features'], x[:, MASS], self.continued)
        fraction = cfg['continued_weight']
        def mean(name):
            return fraction*shared[name]+(1.-fraction)*only[name]
        logits = mean('logits')
        tree = tree_scores(projection['trees'], self.tree)
        logits += cfg['tree_weight']*(tree-logits[:, 1])[:, None]
        mass = mean('mass')
        w = cfg['direct_weight']
        point = (1.-w)*quantile(mass, .5)+w*mean('q')
        low = quantile(mass, cfg['tail_probability'])
        high = quantile(mass, 1.-cfg['tail_probability'])
        if not np.isfinite(logits).all() or not np.isfinite(point).all():
            raise ValueError('Non-finite screen output')
        return dict(logits=logits, point=point, low=low, high=high,
                    only=only['logits'], continued=shared['logits'], tree=tree,
                    disagreement=np.abs(logistic(only['logits'][:, 1])-logistic(shared['logits'][:, 1])))

    def _transfer(self, end, pred, proj, sim):
        cfg = self.meta['transfer'][end]
        bank = self.base.bank
        mask = self.base.masks[end]
        regressor = self.bridge[end]
        x, h = bank['x'][mask], bank['h'][mask].astype('f')
        v = self.bridge['v'][mask]
        p = proj['prior'][:, INDEX[end]].copy().astype(float)
        # The pair of kernels share the structural part. Both sets of dual coefficients
        # use exactly the same ordered rows as the parent reference bank.
        for k, gain in enumerate(cfg['gains']):
            design = gram(proj['d'], proj['pc'], proj['v'], sim[:, mask], x, h, v, gain)
            p += (design@regressor[:, k]) / len(cfg['gains'])
        factor = np.full(len(p), cfg['weight'])
        if cfg['protect']:
            factor *= np.clip((pred+5.4)/1.3, 0., 1.)
        return pred+factor*np.clip(p-pred, -1., 1.), factor, p

    def legacy(self, parts, sc, proj, ends, calibrated=True):
        req = [e for e in ends if e in CHANGED]
        if not req:
            return {}
        opts = self.meta
        base = self.base
        mu, sig, dom, sim = parts
        parents = component_predictions(mu, base.meta['weights'])+np.array(base.meta['bias'])
        old = parents.copy()
        factors = np.zeros_like(parents)
        estimates = parents.copy()
        for end, j in INDEX.items():
            if end in req or ('auto' in req and j in (1, 2)):
                parents[:, j], factors[:, j], estimates[:, j] = self._transfer(end, old[:, j], proj, sim)
        if 'auto' in req:
            route = opts['route']
            g = logistic(dom*base.meta['route']['slope']+base.meta['route']['offset'])
            z = tree_scores(proj['trees'], self.route)
            cls = logistic(z*route['slope']+route['offset'])
        result = {}
        for end in req:
            mix = np.zeros_like(parents)
            if end == 'auto':
                mix[:, 0] = 1.-g
                mix[:, 1] = g*(1.-cls)
                mix[:, 2] = g*cls
                oldp = base.meta['route']['buffer']
                original = (1.-g)*old[:, 0]+g*((1.-oldp)*old[:, 1]+oldp*old[:, 2])
            else:
                mix[:, INDEX[end]] = 1.
                original = old[:, INDEX[end]]
            pred = (mix*parents).sum(1)
            top = top_references(sim, base.masks[end])
            near = sim[np.arange(len(top)), top[:, 0]]
            unseen = np.array([s not in base.scaffolds[end] for s in sc])
            parts_pred = (mu*mix[:, None, :]).sum(2)
            uncertainty = np.clip(parts_pred.std(1), 0., 2.5)
            spread = np.clip((sig*mix).sum(1), .05, 2.5)
            dis = np.abs(pred-original).clip(0., 2.)
            disagreement = np.abs(old[:, 1]-old[:, 2]).clip(0., 2.)
            feat = np.column_stack([np.ones(len(pred)), spread, uncertainty, 1.-near,
                                    unseen, np.clip(-pred-5., 0., 4.), dis, disagreement])
            out = dict(pred=pred, features=feat, values=parts_pred, mix=mix, top=top, near=near,
                       unseen=unseen, previous=original, gain=(mix*factors).sum(1),
                       secondary=(mix*estimates).sum(1), kernel_shift=(mix*(parents-old)).sum(1))
            if calibrated:
                out['scale'], out['half'], out['stratum'], out['n'] = intervals(feat, mix, end, opts)
                if not np.isfinite(pred).all() or not np.isfinite(out['half']).all() or (out['half'] <= 0).any():
                    raise ValueError('Invalid 1.4 estimate')
            result[end] = out
        return result
