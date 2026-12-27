"""Portable computation shared by the development audit and the 1.4 screen."""
import numpy as np

LOW = float(np.log10(3.))
HIGH = float(np.log10(140.))
GRID = np.linspace(LOW, HIGH, 41)
TARGETS = (1., 10., 30.)


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -40., 40.)))


def linear(z, state, name):
    out = z @ state[name+'.weight'].T
    if name+'.bias' in state:
        out += state[name+'.bias']
    return out


def block(z, state, layer, bn):
    out = linear(z, state, 'parent.'+layer)
    norm = 'parent.'+bn+'.'
    out -= state[norm+'running_mean']
    out /= np.sqrt(state[norm+'running_var']+np.float32(1.e-5))
    out *= state[norm+'weight']
    out += state[norm+'bias']
    return out*logistic(out)


def single_head(data, mw, state):
    """Evaluate a continued or fresh readout, optionally including a 41-point response law."""
    d, h, fp, prior = data
    views = [block(d, state, 'desc.0', 'desc.1'), block(h, state, 'graph.1', 'graph.2')]
    if 'parent.fp.1.weight' in state:
        views.append(block(fp, state, 'fp.1', 'fp.2'))
    v = block(np.column_stack(views), state, 'trunk.0', 'trunk.1')
    z = block(v, state, 'trunk.4', 'trunk.5')
    t = linear(z, state, 'readout')
    c = t[:, 0] + 1.35*np.log(np.asarray(mw, dtype='f')/300.)
    logits = np.column_stack((c+np.logaddexp(t[:, 1], 0.), c, c-np.logaddexp(t[:, 2], 0.)))
    result = dict(logits=logits, q=LOW+(HIGH-LOW)*logistic(t[:, 3]),
                  base=linear(z, state, 'parent.residual')+prior)
    if 'mass.weight' in state:
        raw = linear(z, state, 'mass')
        mass = np.exp(raw - raw.max(1, keepdims=True))
        result['mass'] = mass / mass.sum(1, keepdims=True)
    return result


def quantile(mass, p):
    """Invert a binned CDF. Preserve explicit probability at both clipping limits."""
    cdf = np.cumsum(mass, 1)
    k = np.minimum(np.sum(cdf < p, axis=1), len(GRID)-1)
    row = np.arange(len(k))
    w = np.maximum(1.e-12, mass[row, k])
    offset = np.clip(.5-(cdf[row, k]-p)/w, -.5, .5)
    return GRID[k]+(GRID[1]-GRID[0])*np.where((k == 0) | (k == len(GRID)-1), 0., offset)


def predictions(data, mw, states):
    results = [single_head(data, mw, state) for state in states]
    return {k:np.mean([v[k] for v in results if k in v], axis=0, dtype=float)
            for k in ('base', 'logits', 'q', 'mass') if any(k in v for v in results)}


def protocol_mask(mw):
    um = np.array(TARGETS)[None, :]*1000./np.asarray(mw)[:, None]
    return (um >= .1) & (um <= 150.)


def score_mass(mass, mw):
    """Estimate tail areas only within the clipped region. Discard any out-of-range requests."""
    t = np.log10(1000 * np.array(TARGETS)[None, :]/np.asarray(mw)[:, None])
    fractions = np.clip(.5+(GRID[None, None, :]-t[:, :, None])/(GRID[1]-GRID[0]), 0., 1.)
    fractions[:, :, 0] = (t <= LOW)
    fractions[:, :, -1] = (t <= HIGH)
    s = np.sum(fractions*mass[:, None, :], 2)
    return np.where((t > LOW) & (t <= HIGH), s, np.nan)
