# Research snapshot for 1.4

This folder preserves the training, selection, scoring and source-audit scripts. The accompanying [Chinese methods](../../docs/METHODS-1.4.zh-CN.md) and [aggregate results](../../results/v14/overview.json) describe the delivered run. It was a local experiment without public preregistration. The 1.3 parent was commit `5427113dc711b836da74be43e4e9cc052bc0eb70`.

## Review with just the package

At the application root, run `python verify.py`, `python -m unittest discover -s tests` and `python smoke_test.py --device cpu`. The audit can be inspected offline without any original observations. Open [the report](../../results/report-1.4.html) or read [the inventory with per-network provenance](../../results/v14/inventory.json). The graph-only and Windows packages support inference and validation. Use the full Python source tree for the study scripts.

## What the counts mean

The 1.3 fit set has 20,013 distinct connectivities, with multiple measurements for some structures. The 35,355 incoming fits are additional connectivities. Rehearsal uses 21,156 earlier observations plus the 35,355 new rows. The temperature fit reuses 107 old fit identities. Trial epochs and training examples are separate counts. All 31 candidate neural fits, totaling 987 epochs across different schedules, are summarized in [training.csv](../../results/v14/training.csv). Post-selection matched initialization checks add six two-stage runs (340 further epochs). No test rows were used to choose the blend.

The [protocol](protocol.md) and [pre-fit addendum](plan.md) describe the initial decisions. [Response-distribution](distribution.md) and [second-measurement](second.md) notes cover additional development work. The [decision record](decision.md) precedes calibration. The numerical model files, calibration and evaluation code were hashed before scoring the test and external panels. The application, documentation, independent checks and report were then completed. The matched controls were created after selection and before opening the new evaluation tables. Scripts emit the local lock records and refuse to run training after candidate selection.

## Training environment and layout

The actual run used Python 3.12 on Windows, RDKit 2026.09.1, PyTorch 2.13.0 with CUDA 12.6, NumPy 2.5.4, SciPy 1.18.1, CatBoost 1.2.10, threadpoolctl and psutil. Use the exact archived inputs to reproduce the original partitions. The scripts address a **separate experiment workspace**, with the following sibling directories.

- `MolAstria-1.4/` contains the full source and the unchanged parent files listed in `model-files.json` under `.models/`. Use a fresh copy without a deployed `.models/v14` directory. Keep the distributed application intact.
- `MolAstria-1.2/` contains the original local raw tables, historical features, identity ledger, exclusion tables and cache. `lab13/` contains the exact 1.3 research layout described by [the previous pipeline](../v13/README.md), including its measured fit, development and calibration files, prior feature matrices, archived panel results and QDB.257 inventory.
- `lab14/` is the working copy of these scripts. Copy the scripts here and create `raw/`, `results/`, `cache/` and `trials/` in an empty workspace. The script paths are deliberately relative. The private registries and per-molecule outcomes are absent from the distribution. A fresh fit needs the prior research archives, which cannot be reconstructed from the application weights.

Run `aid.py` to fetch the two public [PubChem assay](https://pubchem.ncbi.nlm.nih.gov/bioassay/1996) snapshots when needed. The versioned study checked all SIDs and retained their original qualifiers. The released loader normalizes the official SIDs' structures directly. During development an identical SMILES lookup for most records accelerated preparation. `source_audit.py` later regenerated every retained identity directly from the original PubChem files. The CSV digest checks deliberately stop on a changed snapshot, including changes in row order or compressed representation.

Place the `AqueousSolu.csv` table from [SolProp v1.2](https://zenodo.org/records/5970538) in `lab14/raw/`. Cite [Vermeire et al., JACS (2022)](https://doi.org/10.1021/jacs.2c01768). Only the 298 K aqueous table is used. The earlier raw archive supplies [BigSolDB 2.2](https://zenodo.org/records/22648301) and the pure-water endpoints from [MixtureSolDB](https://zenodo.org/records/18660057). All sources, modifications and parent acknowledgments are listed in [ATTRIBUTION.md](../../ATTRIBUTION.md).

## Ordered commands

Run in the separate `lab14` workspace. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 2. The training scripts choose CUDA when available and limit the PyTorch allocator. Numerical ordering, tree decisions and checkpoint selection may differ on other machines. A rerun should have its own lock records.

```sh
python inventory.py
python catalog.py ncats s1996
python split.py
python aqua_scan.py
python series.py
python encode.py assay
python encode.py sol
python encode.py thermal
python lock.py
python learn14.py transfer:147:44 rank:147:44 margin:147:44 finger:147:44 low:147:44 diverse:147:44 cold:147:44 cold_rank:147:44
python learn14.py low:421:58 diverse:421:50 finger:421:50 cold_rank:421:44 low:982:58 diverse:982:50 finger:982:50 cold_rank:982:44
python thermal_fit.py
python second_fit.py
python parent14.py legacy:dev assay:dev
python boost14.py
python distribution_fit.py low-147:1 diverse-421:2 finger-982:3 finger-147:2 low-421:3 diverse-982:1 cold_rank-982:1
python graph_data.py
python atom_fit.py law1-low-147:64:3:448:36 law3-finger-982:80:4:729:38
python single_fit.py 74:192:1:51 276:256:0:54 325:256:1:56 812:192:0:52 127:192:1:52 935:256:1:52
python bridge_fit.py
python route.py
python devstudy.py
python select_assay.py
python select_transfer.py
python deploy_fit.py
python deploy_fit.py seal
python calibration.py prob
python calibration.py interval
python matched.py
python evaluate14.py final
python evaluate14.py assay thermal legacy
python source_audit.py
```

Deployment settings in `deploy_fit.py` describe this selected run. Reproductions of other configurations should preserve the original evaluation and use new decisions and independent validation. The package stores the 1.4 arrays in a separate 19-file manifest. The NN export removes BN update counters. Symmetric tree splits are converted to numeric arrays. For the on-device parity study `live_requests.py` selects 590 raw SMILES using the locked indices. Run `live_inference.py cpu` and `live_inference.py gpu` with the application as the current working directory, and `live_inference.py portable` using the portable distribution in its working directory. Then run `live_requests.py cpu gpu portable` from the study directory. No sample labels or request lists are included here.

## Main caveats

The nominal interval target is marginal. It does not guarantee individual, temperature-series or cross-protocol coverage. AID and NCATS both record limits, so the scoring denominators differ by event. Calibration of the 1 mg/L event was particularly weak off protocol. New-scaffold performance means exclusion relative to supervised training. Unsupervised pretraining overlap was not audited. Historical panels already informed which questions to investigate. The two-reference curve comparison uses extra laboratory information and a secant in reciprocal temperature. It is not a structure-only accuracy claim.
