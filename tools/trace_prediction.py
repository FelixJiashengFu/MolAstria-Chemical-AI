"""Trace the published coumarin query through the v1.2 inference path.

This diagnostic intentionally uses internal module names at the pinned release.
It exports no training rows. Run it after download_model.py.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from molsol.predict import Predictor
from molsol.common import ART, MODEL_DIR
from catboost import CatBoostRegressor
from molsol.chemistry import parse, bits, descriptors
from molsol.graphs import graph, collate
from molsol.spatial import geometry, encode
from molsol.stack import scale_input
from molsol.kernel import prior, mixed, represent
from second.shared import context_features


def trace(device):
    smi = "O=c1ccc2ccccc2o1"
    model = Predictor(device=device)
    result = model.predict(smi)
    if "error" in result:
        raise ValueError(result["message"])
    dev = model.device
    mol = parse(smi)[0]
    x = descriptors(mol)[None, :]
    b = bits(mol)[None, :]
    g = collate([graph(mol)], dev)
    xyz, ff, status, seed = geometry(smi)
    if status != 0:
        raise RuntimeError("Conformer did not converge")
    cache = model._resources
    data = {"smiles": smi, "device": dev, "forcefield": ff, "seed": seed}
    components = result["components"]
    meta = model.meta["models"]["precision"]
    w = meta["weights"]
    with torch.inference_mode():
        h = cache["chemeleon"](g).cpu().numpy()
        r = encode(cache["encoder3d"], [xyz], dev)
        full = torch.as_tensor(np.column_stack([x, h, r]), dtype=torch.float32, device=dev)
        _, tab = cache["v12_tabicl"]
        context = context_features(x, h, r, tab)
        data["shapes"] = {name: list(a.shape) for name,a in [
            ("D", x), ("B", b), ("atoms_2d", g.v), ("bonds_directed", g.e),
            ("H", h), ("coordinates", xyz["pos_rdkit"]), ("atom_codes", xyz["node_codes"]),
            ("atom_scalars", xyz["node_float"]), ("edge_codes", xyz["edge_codes"]),
            ("R", r), ("fusion_input", full), ("context_query", context)]}
        data["fusion"] = {}
        for seed, m in zip([97,347],cache["v12_nn_long"],strict=True):
            old_path = m.parent(full)
            updated = m(full)
            delta = (updated-old_path)[0]
            torch.testing.assert_close(delta,delta.mean().expand_as(delta),atol=1e-6,rtol=0)
            norm = ((full-m.parent.mean)/m.parent.scale).clamp(-4,4)
            a, z = m.phys(norm[:, :x.shape[1]]), m.geo(norm[:, -r.shape[1]:])
            gate = m.ctrl(torch.cat((a,z),1)).sigmoid()
            check = 3*torch.tanh(m.res(a*gate+z*(1-gate))/3)
            torch.testing.assert_close(delta.mean(),check.squeeze(),atol=1e-6,rtol=0)
            data["fusion"][str(seed)] = {
                "updated_trunk_mean_without_correction":old_path.mean().item(),
                "gate_min_mean_max":[gate.min().item(),gate.mean().item(),gate.max().item()],
                "shared_correction":check.item(),"corrected_members":updated[0].tolist(),
                "corrected_mean":updated.mean().item()}
    m = np.mean([a["corrected_mean"] for a in data["fusion"].values()])
    np.testing.assert_allclose(m,components["fusion"],atol=1e-4)
    state = model.ext.parent.state
    beta = state["beta"]
    old, new = cache["v12_repr"]
    q = represent(x,b,r,state)
    with np.load(MODEL_DIR/"v12/kernel_joint.npz") as kernel:
        assert float(kernel["factor"])==0.
        alpha = kernel["alpha"]
    terms = np.r_[mixed(q,old)[0],mixed(q,new)[0]] * alpha
    cut = len(model.ext.parent.index)
    data["kernel"] = {"fixed_trend":float((prior(x)@beta)[0]),
                      "older_rows_updated_coefficients":float(terms[:cut].sum()),
                      "added_rows":float(terms[cut:].sum())}
    np.testing.assert_allclose(sum(data["kernel"].values()),components["spatial"],atol=2e-4)
    cols = json.loads((ART/"hybrid_bits.json").read_text("utf-8"))
    cat_input = np.column_stack([x,b[:,cols]])
    data["tree_predictions"] = [float(CatBoostRegressor().load_model(
        str(MODEL_DIR/f"v12/hybrid_{s}.cbm")).predict(cat_input,thread_count=1)[0]) for s in (7,71)]
    np.testing.assert_allclose(np.mean(data["tree_predictions"]),components["hybrid"],atol=1e-6)
    data["branches"] = {k:{"weight":v,"logS":components[k],"term":v*components[k]} for k,v in w.items()}
    point = sum(item["term"] for item in data["branches"].values())
    s_in = scale_input(x,np.array([result["max_tanimoto"]]),np.array([point]),
                       np.array([[components[k] for k in w]]))
    estimate = float(model.cat("scale_precision").predict(s_in,thread_count=1)[0])
    scale = float(np.clip(.7*estimate+.3*meta["global_mae"],.25,1.8))
    assert result["transfer_weight"]==1.
    q = model.ext.meta["quantiles"][result["calibration_group"]]["selected"]
    data["calibration_group"]=result["calibration_group"]
    data["parent_logS"]=result["parent_logS"]
    data["version"]=result["model_version"]
    data["interval"] = dict(local_error_estimate=estimate,scale=scale,q=q,
                            half_width=q*scale,lower=point-q*scale,upper=point+q*scale)
    data["prediction"] = {k:result[k] for k in ["logS","mol_L","mg_L","molar_mass","max_tanimoto",
                                                 "in_training","known_scaffold"]}
    np.testing.assert_allclose([point,point-q*scale,point+q*scale],
                               [result["logS"],result["lower90"],result["upper90"]],atol=1e-6)
    np.testing.assert_allclose(point,-1.794731,atol=.001)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="auto",choices=["auto","cpu","cuda","mps"])
    parser.add_argument("--out",type=Path,help="Create a new JSON file instead of printing")
    args = parser.parse_args()
    output = json.dumps(trace(args.device),indent=2,allow_nan=False)
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            f.write(output+"\n")
    else:
        print(output)
