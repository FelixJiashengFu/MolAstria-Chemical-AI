"""Water temperature response. No physical constants beyond the kelvin offset are fitted."""
from __future__ import annotations

import numpy as np

from .chemistry import NAMES

ROOM = 298.15
BASIS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
         "NumRotatableBonds", "aromatic_fraction", "RingCount", "FractionCSP3",
         "COOH", "amine", "aza", "halogen", "max_aromatic_system", "nN", "nO"]


def inverse_k(t):
    """1,000 inverse kelvin relative to 25 °C. Warm temperatures have a positive sign."""
    return 1000.0 * (1 / ROOM - 1 / np.asarray(t, dtype=float))


def thermal_kernel(kind, query, bank):
    """The same kernel is used for group validation and inference."""
    if kind == "fingerprint":
        prod = query @ bank.T
        count = query.sum(1)[:, None] + bank.sum(1)[None, :]
        return prod / np.maximum(count - prod, 1.)
    mean = bank.mean(0)
    denom = np.maximum(bank.std(0), 1.e-6)
    q, r = [np.clip((a - mean) / denom, -3., 3.) for a in (query, bank)]
    dot = (q @ r.T) / q.shape[1]
    if kind == "linear":
        return dot
    dist = (q*q).mean(1)[:, None] + (r*r).mean(1)[None, :] - 2*dot
    return 1 / (1 + np.maximum(0., dist))


def thermal_features(kind, x, b, h):
    if kind == "fingerprint":
        return b.astype(float)
    if kind == "graph":
        return h.astype(float)
    if kind == "all":
        return x.astype(float)
    return x[:, [NAMES.index(n) for n in BASIS]].astype(float)


def predict_slopes(x, b, h, model, arrays):
    slope = np.full(len(x), model["intercept"], dtype=float)
    for i, item in enumerate(model["terms"]):
        q = thermal_features(item["kind"], x, b, h)
        k = thermal_kernel(item["kind"], q, arrays[f"bank{i}"])
        slope += k @ arrays[f"dual{i}"]
    return np.clip(slope, -3., 5.)


def offset(slope, kelvin, anchor, curvature):
    u, v = inverse_k(kelvin), inverse_k(anchor)
    return (u - v) * (slope + curvature * (u + v))


def check_temperatures(values, reference_c=25., reference_logs=None):
    if isinstance(values, (str, bytes)):
        raise ValueError("Supply temperatures in degrees Celsius as numbers.")
    values = tuple(values)
    if any(isinstance(x, (bool, np.bool_)) for x in (*values, reference_c, reference_logs)):
        raise ValueError("Boolean values cannot specify a temperature or a solubility.")
    values = tuple(float(t) for t in values)
    if not values or len(values) > 101:
        raise ValueError("Specify between 1 and 101 temperatures.")
    ref = float(reference_c)
    if not all(10. <= t <= 60. for t in (*values, ref)):
        raise ValueError("Use 10 to 60 °C for targets and reference.")
    if reference_logs is None and ref != 25.:
        raise ValueError("A reference away from 25 °C requires a measured logS.")
    if reference_logs is not None and not -30. <= float(reference_logs) <= 2.:
        raise ValueError("Expected a finite reference in log10(mol/L) from -30 to 2.")
    return values, ref, None if reference_logs is None else float(reference_logs)


def check_pair(anchor, observed, second_c, second_logs):
    if second_c is None and second_logs is None:
        return None
    if observed is None or second_c is None or second_logs is None:
        raise ValueError("Two measurements require both temperatures and both logS values.")
    if any(isinstance(x, (bool, np.bool_)) for x in (second_c, second_logs)):
        raise ValueError("The second observation must be numeric.")
    other, value = float(second_c), float(second_logs)
    if not 10. <= other <= 60. or not -30. <= value <= 2.:
        raise ValueError("Use 10 to 60 °C and finite logS values in [-30, 2].")
    if abs(other - anchor) < 10. - 1.e-9:
        raise ValueError("Separate the two measurements by at least 10 °C.")
    return other, value


def paired_estimate(kelvin, a, ya, b, yb, population, retain):
    """Interpolate in inverse T. At retain=1 the secant is also used outside the bracket."""
    u, va, vb = inverse_k(kelvin), inverse_k(a), inverse_k(b)
    measured = (yb - ya) / (vb - va)
    edge = np.clip(u, min(va, vb), max(va, vb))
    return ya + (edge - va) * measured + (u - edge) * (population + retain * (measured - population))


def temperature_curve(water, slope, model, temperatures, reference_c=25., reference_logs=None,
                      second_c=None, second_logs=None):
    """Return an exploratory curve with a conditional or a structure-only calibration."""
    temps, anchor, observed = check_temperatures(temperatures, reference_c, reference_logs)
    pair = check_pair(anchor, observed, second_c, second_logs)
    if "error" in water:
        return dict(water, endpoint="temperature")
    measured = observed is not None
    base = observed if measured else water["logS"]
    mw = water["molar_mass"]
    calibration = model["calibration"]
    rows = []
    for t in temps:
        step = float(offset(slope, t+273.15, anchor+273.15, model["curvature"]))
        supplied = measured and t == anchor
        if pair is not None:
            other, value = pair
            predicted = paired_estimate(t+273.15, anchor+273.15, observed, other+273.15, value,
                                        slope, model["retain"])
            supplied = t in (anchor, other)
            step = float((value if t == other else predicted) - base)
            du = min(abs(inverse_k(t+273.15) - inverse_k(r+273.15)) for r in (anchor, other))
            q = calibration["pair_q"]
            half = 0. if supplied else (None if q is None else q * (.03 + float(du)))
        elif measured:
            du = abs(inverse_k(t+273.15) - inverse_k(anchor+273.15))
            half = calibration["relative_q"] * (.03 + float(du)) if t != anchor else 0.
        else:
            half = calibration["absolute_q"]
        y = float(pair[1]) if pair is not None and t == pair[0] else float(base + step)
        kind = "anchor" if supplied else "model"
        if pair is not None and not supplied:
            kind = "interpolation" if min(anchor, pair[0]) < t < max(anchor, pair[0]) else "extrapolation"
        extreme = y > np.log10(1500./mw)
        rows.append(dict(temperature_C=t, delta_logS=step, logS=y, mol_L=10.**y,
                         mg_L=None if extreme else 10.**y*mw*1000., extreme=bool(extreme),
                         method=kind, lower90=None if half is None else y-half,
                         upper90=None if half is None else y+half, anchor_supplied=supplied))
    cal_n = calibration["pair_n"] if pair is not None else calibration["n"]
    notes = ["纯水温度趋势仅供探索。请保持同一固体形式和测量条件，不能外推相变或 pH 效应。",
             "区间仅用 %d 个分子校准，标称 90%%，不保证个体或新条件覆盖。" % cal_n]
    actual = float(slope)
    if any(r["extreme"] for r in rows):
        notes.append("部分结果对应极高浓度，已隐藏其质量浓度。请核对数据和适用条件。")
    if pair is not None:
        actual = float((pair[1] - base)/(inverse_k(pair[0]+273.15)-inverse_k(anchor+273.15)))
        notes.append("按绝对温度的倒数连接两个实测点。两点外按同一斜率外推，需要额外核实。")
        if calibration["pair_q"] is None:
            notes.append("独立校准分子不足，未给出双点模式区间。")
    if measured:
        notes.append("参考值视为准确实测值，区间不含参考测量误差。验证时参考点在 20–30 °C。")
        if abs(anchor-25.) > 5.:
            notes.append("参考温度超出验证所用的锚点范围，趋势和区间需要额外核实。")
    else:
        notes.extend(water.get("warnings", ()))
        notes.append("没有输入实测值。把常规水相估计作为 25 °C 起点，绝对浓度的不确定性较大。")
    return dict(model_version="1.4", endpoint="temperature", input=water["input"],
                canonical=water["canonical"], molar_mass=mw, reference_C=anchor,
                reference_logS=float(base), reference_kind="two_measured" if pair else ("measured" if measured else "estimated_water"),
                second_C=pair[0] if pair else None, second_logS=pair[1] if pair else None,
                slope=actual, population_slope=float(slope), curvature=model["curvature"], exploratory=True,
                calibration_n=cal_n, points=rows, warnings=notes)
