# MolAstria Chemical AI

**[简体中文](README.zh-CN.md)** · [Model weights](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI) · [Source code](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI) · [Evaluation](results/comparison.json) · [Credits](ATTRIBUTION.md)

Estimate **aqueous solubility near room temperature** from a SMILES string. Each prediction includes a concentration, a nominal 90% interval, the closest measured reference molecules and warnings about the model's scope. The CLI, Python API and Chinese desktop interface run locally.

![Coumarin. The 1.1 estimate is −1.841 logS or 14.4 mmol/L, with a nominal 90% interval from −3.294 to −0.388 logS.](coumarin-en.png)

The wide interval matters. Coumarin has a familiar scaffold, but the exact connectivity was absent from fitting. Treat the estimate as a starting point for screening. One logS unit corresponds to a tenfold concentration difference.

## Run the example

Use a fresh **Python 3.12** environment. Allow about 531 MiB for the model and additional space for PyTorch and its dependencies. The download script fetches only model assets from a pinned Hugging Face commit into `.models/`. It checks every file against the tracked SHA-256 manifest. Run `python download_model.py --check` to check an existing download offline.

```bash
git clone https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python smoke_test.py
python -m molsol.cli --smiles "O=c1ccc2ccccc2o1"
```

The smoke test checks both modes against the saved coumarin results and verifies that a salt is rejected. The tested setup uses Windows x64, PyTorch 2.13.0 with CUDA 12.6, RDKit 2026.09.1 and an RTX 2080. On that platform you can substitute `requirements-win.txt` for `requirements.txt` to match the pinned environment. The portable list requires the same RDKit version. Other platforms have not been validated. Use the bundled predictor for this custom ensemble.

## Choose a mode

| Mode | When to use it | Coumarin logS |
|---|---|---:|
| `precision` · 1.1 | Assess a short list using a computed 3D conformer and updated models | −1.841 |
| `fast` · 1.0 | Screen batches from 2D structure on CPU or GPU | −2.001 |
| `--original` · 1.0 precision | Compare the same input with the earlier checkpoint | −1.903 |

### Python

```python
from molsol.predict import Predictor

model = Predictor(device="auto")
result = model.predict("O=c1ccc2ccccc2o1", mode="precision")
if "error" in result:
    raise ValueError(result["message"])
print(result["logS"], result["lower90"], result["upper90"])
print(result["mg_L"], result["max_tanimoto"], result["warnings"])
```

Reuse the predictor with `model.predict_many(smiles, mode="fast")` for multiple molecules. Set `device="cpu"` to disable CUDA or `continuation=False` to load the original precision checkpoint.

### CSV and desktop

```bash
python -m molsol.cli --mode fast --device cpu --csv examples.csv --out estimates.csv
python -m molsol.cli --original --smiles "O=c1ccc2ccccc2o1"
```

Use a UTF-8 CSV with a `SMILES` column and an optional `id`. An existing output file will not be overwritten. Invalid rows retain their IDs and error messages. Exit code 2 indicates partial success. To launch the optional Chinese desktop app, run the following in a graphical session.

```bash
python -m pip install PySide6-Essentials==6.12.1
python -m molsol.desktop
```

## What the results mean

`logS` is log₁₀[S / (mol·L⁻¹)]. The fields `lower90` and `upper90` use the same scale. `mol_L` and `mg_L` give the point estimate in concentration units. `in_training` checks connectivity. `max_tanimoto` measures Morgan fingerprint similarity. A score of 1 can occur for distinct molecules.

The 605 filtered EPA S2 structures were excluded from fitting, model selection and interval calibration. The two precision modes were compared on identical inputs.

| Paired test | 1.0 | 1.1 |
|---|---:|---:|
| MAE, logS ↓ | 0.819 | **0.765** |
| RMSE, logS ↓ | 1.170 | **1.119** |
| R² ↑ | 0.701 | **0.727** |
| MAE on 250 molecules with unseen scaffolds ↓ | 0.923 | **0.875** |
| Within a factor of 10 | 430/605 | 452/605 |
| Nominal 90% interval coverage | 88.9% | 88.9% |
| Errors greater than a factor of 100 | 46 | 47 |

MAE fell by **6.6%**. The paired difference was −0.054 logS with a 95% scaffold bootstrap interval of [−0.076, −0.024] across 288 groups. Coverage was 87.6% on the unseen-scaffold subset. The additional training data and model updates both changed, so the comparison cannot isolate the effect of architecture alone. [Full metrics](results/comparison.json) · [Earlier panels](results/retention.json)

## Scope and limitations

- Submit one carbon-containing molecule with zero net charge, 3–70 heavy atoms and elements from H, B, C, N, O, F, Si, P, S, Cl, Br, I. Salts, mixtures, isotope labels and radicals fall outside the supported scope.
- Predictions do not resolve exact pH, temperature, crystal form or ionization equilibrium. Precision mode requires a converged conformer. The EPA compilation often lacks temperature metadata, and some upstream providers overlap with earlier collections.
- Use measurements to confirm decisions involving precise concentrations. A nominal interval is a population-level calibration target, not a guarantee for an individual structure.

## Model and data

The precision ensemble combines CatBoost, kernel regression on Monroe features, a locally trained fusion network using CheMeleon and Monroe, and TabICLv2 in-context regression. Version 1.1 resumed the original fusion weights, added a gated residual and extended the trees, kernel system and reference context while retaining the four outer coefficients.

The snapshot contains labeled reference tables and model matrices for 4,923 AqSolDBc structures and 1,173 EPA S1 additions. A further 260 molecules supported development and 219 supported calibration. The release is for inference. The original workbooks and training environment are excluded. See [data versions, processing, citations and license notices](ATTRIBUTION.md) before reuse.
