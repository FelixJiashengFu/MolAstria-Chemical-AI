# MolAstria Chemical AI 1.3.0

[GitHub v1.3.0](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.3.0) · [Windows x64](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Windows-x64.zip) · [Graph Python](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Graph.zip) · [Full Python](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Full.zip) · [Hugging Face weights](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.3.0)

[简体中文](README.zh-CN.md) · [Validation report in Chinese](results/report-1.3.html) · [Metrics CSV](results/v13/metrics.csv) · [Credits](ATTRIBUTION.md) · [Previous 1.2 guide](README-1.2.md)

Predict aqueous solubility from a single neutral organic SMILES, locally. A single structure pass yields five views with estimates in log₁₀(mol/L), mol/L and mg/L, nominal 90% prediction intervals and three matching experimental neighbors. No conformer search is needed for 1.3.

![Local desktop with five measurement views](docs/figures/desktop-1.3.png)

## Choose a measurement

| CLI endpoint | Meaning |
|---|---|
| `auto` | General aqueous estimate combining historical water, literature aqueous and near-neutral measurements according to structure |
| `water` | Conventional aqueous measurements resembling AqSolDBc and EPA data, with heterogeneous protocols |
| `buffer` | Buffered or near-neutral assay view without precise pH control |
| `intrinsic` | S₀ estimate with an explicit structure-dependent transfer from paired aqueous observations |
| `kinetic` | Kinetic screening results subject to assay timing and protocol variation |

## Run locally

**Windows x64.** Extract the Windows ZIP completely, then run `Open MolAstria.cmd`. This unsigned CPU build includes its own Python runtime and uses NumPy instead of a separate PyTorch installation. `Check.cmd` verifies the files. [Library notices and source](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Library-Sources.zip) include Qt, PySide6, Shiboken6 and Cairo.

**Python 3.12.** The Graph archive includes 30 files for 1.3 inference. The Full archive includes all 72 model files, with 1.0–1.2 for comparison. GitHub’s automatic source archives require a separate model download. For a source checkout, run the following commands in an isolated Python environment.

```bash
git clone --branch v1.3.0 https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python verify.py
python smoke_test.py
```

For the ready-to-use Graph archive, extract it and run the following commands. Full installations should keep the dependencies in `requirements.txt` for legacy modes.

```bash
python -m pip install -r requirements-graph.txt
python verify.py
python smoke_test.py
python -m molsol.cli --smiles "O=c1ccc2ccccc2o1"
python -m molsol.cli --endpoint buffer --target-mg-l 100 --smiles "O=c1ccc2ccccc2o1"
python -m molsol.cli --endpoint all --csv examples.csv --out profile.csv
```

For the desktop, add `PySide6-Essentials==6.12.1` and run `python start_desktop.py`. Windows launchers accept a local `.venv` or a virtual environment pointed to by `MOLASTRIA_ENV`. To compare historical models, use the full archive and install `requirements.txt` instead of the smaller graph-only list. `requirements-win.txt` pins the Windows CUDA runtime. The 1.2 macOS device paths are retained. Version 1.3.0 was tested on Windows CPU and NVIDIA CUDA, with no physical Mac validation.

```python
from molsol.predict import Predictor
from molsol.assisted import LabPredictor
from molsol.scenario import ph_scenario

model = Predictor(device="auto", continuation="1.3")
profile = model.profile("CC(=O)Oc1ccccc1C(=O)O")
row = profile["intrinsic"]
if "error" in row:
    raise ValueError(row["message"])
print(row["logS"], row["lower90"], row["upper90"])
print(row["intrinsic_direct_logS"], row["intrinsic_support"])
print(row["neighbors"], row["warnings"])
# Illustrative optional inputs only. Replace with independently known values.
print(LabPredictor().estimate(row, mp_c=135, logp=1.2))
print(ph_scenario(row, kind="acid", pka=3.5, ph=4.1, pka_span=0.2))
```

The CLI and desktop default to graph inference. In a full installation, `Predictor()` keeps the 1.2 Python default. A graph-only installation defaults to 1.3. Request 1.3 explicitly in Python. The full archive preserves `--mode compact`, `--mode precision`, `--version 1.1`, `--original` and `--mode fast`. CSV input requires `SMILES` and accepts an optional `id`. Existing output files are never overwritten. Invalid structures receive an error row and batch status 2.

## Optional inputs

- **Physical properties.** Supply both `--mp-c` in degrees Celsius and `--logp` for the neutral octanol/water partition coefficient with one `--endpoint intrinsic` SMILES. The assisted estimate and the General Solubility Equation are separate output fields. LogD cannot replace neutral logP.
- **Ideal pH scenario.** Supply `--ionization acid` or `base`, `--pka` and `--ph`. Specify the conjugate acid pKa for bases. The optional `--pka-span` propagates a symmetric pKa sensitivity range. The scenario always starts from the structure-only S₀ estimate. It assumes monoprotic ideal equilibrium and ignores activity effects, aggregation, salt and solid-phase changes. Its range has no calibrated coverage at the selected pH.
- **Local assay calibration.** `--calibration measured.csv` accepts independent `SMILES,observed_logS` measurements in log₁₀(mol/L). If present, every `endpoint` entry must match the chosen endpoint. Use one comparable experimental series. At least 12 distinct structures are needed and small series give unstable quantiles. A fixed subset estimates a shrunken residual offset. The remainder calibrates a radius multiplier. The app excludes original fit, development and calibration identities, duplicate keys and tautomer equivalents, and skips adjustment for queries seen in the local reference table. Original values remain in the output. No model files are rewritten.

## Validation and limits

![Paired MAE contrasts with scaffold-bootstrap intervals](results/v13/comparison.en.png)

For Biogen pH 6.8, MAE fell from 0.711 to 0.557 across 2,105 structures. R² remains near zero. For 1,718 recent literature measurements MAE changed from 0.685 to 0.694. For 53 new water records MAE rose from 0.883 to 0.958 and interval coverage moved from 79.2% to 84.9%. Results depend on the requested measurement. The nominal 90% interval is an empirical screening tool.

After inspecting the ChEMBL intrinsic shortfall, we trained an explicit transfer model on 1,143 paired training structures. The original 1.410 and revised 0.664 MAE on 160 ChEMBL intrinsic records constitute a retrospective comparison. On 43 further QsarDB structures held out for the extension, 1.2, the direct 1.3 S₀ model and the transferred estimate yielded 0.881, 0.734 and 0.823 respectively. A high transfer fraction makes S₀ sensitive to the general aqueous model. It does not establish ionization behavior.

On the 874-row historical SolCbio3 benchmark, MAE was 0.805 for 1.2, 0.765 for the direct S₀ model and 0.815 for the paired estimate. With two additional physical inputs the assisted model reached 0.702, with only 75.7% interval coverage. This is a separate input setting from SMILES-only estimation.

The [screening table](results/v13/screening.csv) covers 1, 10 and 100 mg/L thresholds and Spearman rank correlation. Biogen correlation changed from 0.660 to 0.613. See the [retraining comparison](results/v13/reproduction.csv) and the [1.3 methods](docs/METHODS-1.3.zh-CN.md) for splits, inputs, algorithms and calibration.

Scope is a single net-neutral carbon-containing molecule with 3–70 heavy atoms. Salts, mixtures, radicals and isotope labels are rejected. Water measurements may vary with pH, solid form, concentration convention and assay conditions. The model may substantially overestimate very poorly soluble compounds. Use matched experiments for confirmation. No raw assays or per-molecule holdout labels are bundled in the application.
