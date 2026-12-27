"""Shared calculations for transfer from the 7.4 screen to conventional endpoints."""
import numpy as np

from .screen_math import logistic
from .chemistry import NAMES

# Use the same group of physically interpretable predictors as the parent readouts.
PHYS = ('MolLogP', 'MolWt', 'TPSA', 'aromatic_fraction', 'NumRotatableBonds',
        'NumHDonors', 'NumHAcceptors', 'FractionCSP3', 'RingCount', 'COOH', 'amine',
        'aza', 'phenol', 'amide', 'max_aromatic_system')
PHYS_IDX = [NAMES.index(k) for k in PHYS]


def phenotype(out, x):
    logits = out['logits']
    centers = np.array([1.75, .75, .05])
    v = np.column_stack(((logits-centers)/2.6, (out['q']-1.6)/.63,
                         (logistic(logits)-.5)*2))
    mw = x[:, NAMES.index("MolWt")]
    use = (x[:, NAMES.index("nN")] > 0) & (mw >= 87.) & (mw <= 591.)
    return (np.clip(v, -3., 3.) * use[:, None]).astype('f')


def gram(x, h, v, sim, bank_x, bank_h, bank_v, gain):
    """Multi-view kernel. Support from chemical similarity and predicted protocol responses."""
    out = .90*sim + .63
    for a, b, weight, linear in (
        (x, bank_x, .35, .06), (h, bank_h, .57, .10),
        (x[:, PHYS_IDX], bank_x[:, PHYS_IDX], .51, .17),
        (v, bank_v, gain*.61, gain*.66),
    ):
        prod = (a@b.T)/a.shape[1]
        dist = (a*a).mean(1)[:, None] + (b*b).mean(1)[None, :] - 2*prod
        out += linear*prod + weight/(1+.85*np.maximum(0, dist))
        if a is v:
            out += .31*gain*prod*sim
    return out


def tree_scores(data, state):
    """Numerical symmetric-tree log-odds, shared with the portable CPU distribution."""
    x = np.asarray(data, dtype='f')
    results = np.zeros(len(x), dtype=float)
    for i in range(0, len(state['starts']), 512):
        sl = slice(i, i+512)
        cols, borders = state['features'][sl], state['borders'][sl]
        leaf = np.zeros((len(x), len(cols)), dtype=np.int32)
        for j in range(cols.shape[1]):
            leaf += (x[:, cols[:, j]] > borders[:, j]).astype(np.int32) << j
        results += state['leaves'][state['starts'][sl]+leaf].sum(1)
    return results*float(state['scale'])+float(state['bias'])
