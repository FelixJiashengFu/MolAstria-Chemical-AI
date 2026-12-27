"""Inspect the pinned release locally. No training data or weight arrays go into the repo."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from catboost import CatBoostRegressor

from download_model import DEST, REVISION, inspect_files, model_manifest

OUT = ROOT / "docs" / "parameters"
FILES = model_manifest()


def read_json(key):
    return json.loads((DEST / key).read_text(encoding="utf-8"))


def load_tensors(key):
    obj = torch.load(DEST / key, map_location="cpu", weights_only=True, mmap=True)
    return obj.get("state_dict", obj), obj.get("config") or obj.get("hyper_parameters")


def catboost(key):
    return CatBoostRegressor().load_model(str(DEST / key))


def export(key, dest):
    """Explicit, opt-in full numeric export of one file outside the checkout."""
    if key not in FILES:
        raise ValueError("Choose a relative path listed in the two model manifests")
    if dest.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new directory outside this repository")
    dest.mkdir(parents=True, exist_ok=False)
    if key.endswith(".cbm"):
        catboost(key).save_model(str(dest / "trees.json"), format="json")
    elif key.endswith((".pt", ".ckpt")):
        tensors, _ = load_tensors(key)
        np.savez(dest / "weights.npz", **{k: t.detach().cpu().numpy() for k, t in tensors.items()})
    elif key.endswith(".npy"):
        np.save(dest / "array.npy", np.load(DEST / key, allow_pickle=False), allow_pickle=False)
    elif key.endswith(".npz"):
        with np.load(DEST / key, allow_pickle=False) as z:
            np.savez(dest / "arrays.npz", **z)
    else:
        raise ValueError("For JSON or CSV files read the original under .models/ directly.")


def csv_text(records):
    f = io.StringIO()
    w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return f.getvalue()


def pack_rows():
    from molsol.chemistry import NAMES, _FUNCTIONS, _GROUPS
    from molsol.stack import SIGNALS
    cat = read_json("artifacts/hybrid_bits.json")
    trend = read_json("artifacts/trend.json")
    with np.load(DEST / "artifacts/tab3d.npz", allow_pickle=False) as p:
        indices = p["cols"].tolist()
    groups = dict(_GROUPS)
    rd = {k for k, _ in _FUNCTIONS}
    prior = ["MolLogP", "MolWt", "NumRotatableBonds", "aromatic_fraction"]
    phys = ["MolLogP", "MolWt", "TPSA", "aromatic_fraction", "NumRotatableBonds",
            "NumHDonors", "NumHAcceptors", "FractionCSP3", "RingCount", "NumHeteroatoms"]
    rows = []
    for i, name in enumerate(NAMES):
        rows.append(dict(index=i, name=name, family="RDKit" if name in rd else "SMARTS" if name in groups else "derived",
                         pattern=groups.get(name, ""), tabicl_column=indices.index(i) if i in indices else "",
                         scale_column=SIGNALS.index(name) if name in SIGNALS else "",
                         prior_column=prior.index(name)+1 if name in prior else "",
                         kernel_phys_column=phys.index(name) if name in phys else ""))
    bits = [dict(input_column=len(NAMES)+i, hybrid_bit=x, trend_bit=y)
            for i, (x, y) in enumerate(zip(cat, trend["bits"], strict=True))]
    return rows, bits


def scan():
    from molsol.spatial import load_model
    from molsol.graphs import DMPNN
    from molsol.fusion import Fusion
    from molsol.neural import dummy, FrozenReadout
    from molsol.transfer import Transfer
    from second.continue_train import Continued
    from tabicl._model.tabicl import TabICL
    from molsol.endpoint_nets import Head
    v13 = read_json("v13/model.json")
    continuation_start = {"v13/tree6x.cbm": 2349, "v13/tree7x.cbm": 2341}

    def module_for(key, cfg):
        if key.startswith("v13/"):
            return Head(**v13["networks"][Path(key).stem])
        if key.endswith("weights.pt"):
            return load_model("cpu")
        if key.endswith(".ckpt"):
            return TabICL(**cfg)
        if "chemeleon" in key:
            return DMPNN()
        if "gated_" in key:
            return Continued(Fusion(), True)
        if "fusion_" in key:
            return Fusion()
        if "head_" in key:
            return FrozenReadout(*dummy())
        if "residual_" in key:
            return Transfer.empty()
        raise ValueError(key)

    tensors, arrays, trees, checkpoints, configs, tree_files = [], [], [], {}, {}, {}
    for key in sorted(FILES):
        path = DEST / key
        if path.suffix in {".pt", ".ckpt"}:
            state, cfg = load_tensors(key)
            if cfg is not None:
                configs[key] = cfg
            model = module_for(key, cfg)
            monroe = key.endswith("weights.pt")
            if not monroe:
                model.load_state_dict(state, strict=True)
            par = dict(model.named_parameters())
            buf = dict(model.named_buffers())
            sums = Counter()
            matched = set()
            for name, tensor in state.items():
                logical = name.replace("._orig_mod.", ".")
                if monroe and not logical.startswith("encoder."):
                    role = "unused_upstream"
                else:
                    logical = logical.removeprefix("encoder.") if monroe else logical
                    if logical in par:
                        role = "parameter"
                    elif logical in buf:
                        role = "buffer"
                    else:
                        raise KeyError(logical)
                    ref = par[logical] if role == "parameter" else buf[logical]
                    if tensor.shape != ref.shape:
                        raise ValueError(name)
                    matched.add(logical)
                sums[role] += tensor.numel()
                tensors.append(dict(file=key, name=name, role=role, shape=str(list(tensor.shape)),
                                    dtype=str(tensor.dtype).replace("torch.", ""), elements=tensor.numel()))
            if not set(par).issubset(matched):
                raise AssertionError(str(set(par) - matched))
            checkpoints[key] = dict(sorted(sums.items()))
            del model, state, par, buf
        elif path.suffix == ".npy":
            a = np.load(path, allow_pickle=False)
            arrays.append(dict(file=key,name=path.stem,shape=str(list(a.shape)),dtype=str(a.dtype),
                               elements=int(a.size),bytes=a.nbytes,coefficients=""))
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                for name in z.files:
                    a = z[name]
                    arrays.append(dict(file=key, name=name, shape=str(list(a.shape)),
                                       dtype=str(a.dtype), elements=int(a.size), bytes=a.nbytes,
                                       coefficients=json.dumps(a.tolist()) if name in {"beta","reg","cols"} and a.size<256 else ""))
        elif path.suffix == ".cbm":
            m = catboost(key)
            counts = m.get_tree_leaf_counts().astype(np.int64)
            depths = np.rint(np.log2(counts)).astype(int)
            if not np.array_equal(2**depths, counts):
                raise ValueError("Non-symmetric tree found")
            scale, bias = m.get_scale_and_bias()
            tree_files[key] = dict(features=len(m.feature_names_), trees=m.tree_count_,
                leaves=int(counts.sum()), depth_histogram=dict(sorted(Counter(depths.tolist()).items())),
                split_levels=int(depths.sum()), scale=scale, bias=bias, model_metadata=m.get_all_params())
            for i,(d,n) in enumerate(zip(depths,counts)):
                stage="base"
                if key in continuation_start:
                    stage = "1.3 initial" if i < continuation_start[key] else "1.3 continuation"
                elif key == "v13/assisted.cbm":
                    stage = "1.3 optional physical inputs"
                elif key=="v12/structure.cbm":
                    stage="1.2 calibration grouping"
                elif key.startswith(("tuned/","v12/")):
                    if i >= (950 if key.endswith("_7.cbm") else 720):
                        stage="1.1 continuation"
                    if i >= (1190 if key.endswith("_7.cbm") else 960):
                        stage="1.2 continuation"
                trees.append(dict(file=key, tree_index=i, depth=d, leaf_slots=n,
                                  stage=stage))
    configs["Monroe"] = read_json("vendor/monroe_src/checkpoints/default/config.json")["encoder"]
    meta = read_json("artifacts/model.json")
    delta = read_json("tuned/delta.json")
    features, bits = pack_rows()
    paths = {
        "precision_1.1": ["pretrained/chemeleon_mp.pt","vendor/monroe_src/checkpoints/default/weights.pt",
                          "pretrained/tabicl-regressor-v2-20260212.ckpt","tuned/gated_97.pt","tuned/gated_347.pt"],
        "precision_1.0": ["pretrained/chemeleon_mp.pt","vendor/monroe_src/checkpoints/default/weights.pt",
                          "pretrained/tabicl-regressor-v2-20260212.ckpt","artifacts/fusion_97.pt","artifacts/fusion_347.pt"],
        "fast_1.0": ["pretrained/chemeleon_mp.pt","artifacts/residual_29.pt"]+
                    [f"artifacts/head_{s}.pt" for s in (19,37,89,173)]}
    delta12 = read_json("v12/model.json")
    heads = [f"v12/{tag}/gated_{seed}.pt" for tag in delta12["config"]["networks"] for seed in (97,347)]
    # The client also evaluates the 1.1 checkpoint for comparison. Count unique
    # files used by a complete call separately from those driving its point estimate.
    paths["precision_1.2_point"] = paths["precision_1.1"][:3]+heads
    paths["compact_1.2_point"] = paths["precision_1.1"][:2]+heads
    paths["precision_1.2_call"] = paths["precision_1.1"]+heads
    paths["compact_1.2_call"] = [p for p in paths["precision_1.2_call"] if not p.endswith(".ckpt")]
    paths["graph_1.3_call"] = ["pretrained/chemeleon_mp.pt"]+[f"v13/{s}.pt" for s in v13["networks"]]
    if sum(checkpoints[k]["parameter"] for k in paths["graph_1.3_call"][1:])!=10562115:
        raise ValueError("Unexpected 1.3 readout parameter count")
    extension = json.loads((ROOT/"results/v14/inventory.json").read_text(encoding="utf-8"))
    screen = []
    for key, entry in extension["networks"].items():
        member = entry["path"]
        with np.load(DEST/member, allow_pickle=False) as z:
            n = sum(z[name].size for name in z.files if name.endswith((".weight",".bias")) and "residual." not in name)
        if entry["sha256"] != FILES[member]["sha256"] or n != entry["screen_parameters"]:
            raise ValueError("Unexpected 1.4 readout "+key)
        screen.append(member)
    summary = dict(revision=REVISION, asset_bytes=sum(v["size"] for v in FILES.values()),
        counts=dict(tensor_rows=len(tensors), array_rows=len(arrays), tree_rows=len(trees), descriptor_rows=len(features), selected_bits=len(bits)),
        neural_modules={k:dict(files=files,parameters=sum(checkpoints[f]["parameter"] for f in files)) for k,files in paths.items()},
        checkpoints=checkpoints, configs=configs, tree_files=tree_files, base_modes=meta["models"],
        trend_beta=read_json("artifacts/trend.json")["coef"], continuation=delta, continuation_1_2=delta12,
        graph_1_3=v13, graph_1_4=extension)
    summary["neural_modules"]["screen_1.4_point"] = dict(
        files=["pretrained/chemeleon_mp.pt", *screen],
        parameters=checkpoints["pretrained/chemeleon_mp.pt"]["parameter"] + extension["screen_parameters"])
    if summary["neural_modules"]["precision_1.1"]["parameters"]!=97766990:
        raise ValueError("Unexpected active parameter count")
    return {"inventory.json":json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
            "tensors.csv":csv_text(tensors),"arrays.csv":csv_text(arrays),"trees.csv":csv_text(trees),
            "features.csv":csv_text(features),"morgan.csv":csv_text(bits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true",help="Update tracked inventories")
    mode.add_argument("--export",nargs=2,metavar=("FILE","NEW_DIRECTORY"))
    args=parser.parse_args()
    if inspect_files():
        raise SystemExit("Missing or changed assets. Run python download_model.py first.")
    torch.set_num_threads(2)
    if args.export:
        export(args.export[0],Path(args.export[1]))
        return
    products=scan()
    if args.write:
        OUT.mkdir(exist_ok=True,parents=True)
    for key,value in products.items():
        path=OUT / key
        if args.write:
            path.write_text(value,encoding="utf8",newline="\n")
        elif path.read_text(encoding="utf8")!=value:
            raise SystemExit(f"Inventory mismatch in {key}. Check the pinned runtime before regenerating.")
    summary=json.loads(products["inventory.json"])
    print(summary["counts"])
    print({k:v["parameters"] for k,v in summary["neural_modules"].items()})
    print("Written" if args.write else "Verified",len(products),"inventory files")


if __name__=="__main__":
    main()
