# MolAstria Chemical AI · 1.2

[简体中文](README-1.2.zh-CN.md) · [GitHub release](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.2.0) · [Model weights](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.2.0) · [Parameter atlas](docs/parameters/README.md) · [Apple Silicon](docs/APPLE.md) · [Credits](ATTRIBUTION.md)

Estimate near-room-temperature **aqueous solubility** from a SMILES string, locally. Each prediction includes log₁₀(S / (mol·L⁻¹)), mol/L, mg/L, a nominal 90% prediction interval and experimental measurements for similar structures. The Python API and JSON return three neighbors. The CSV export includes the closest neighbor.

**Version 1.2** continues the 1.1 checkpoints on 9,628 additional molecules from ChEMBL 37. On 1,718 held-out structures from publications dated 2023 onward, mean absolute error fell from 0.874 to **0.685 logS**. The gain varies by endpoint. On SolCbio3, an intrinsic-solubility panel, error increased from 0.732 to 0.805. The 1.1 model remains selectable.

![Paired MAE changes on eight panels with 95% scaffold bootstrap intervals. Error decreased on three new panels, increased on SolCbio3 and showed no clear change on the other four.](docs/figures/validation-1.2-en.png)

## Run locally

Use a clean Python 3.12 environment with a PyTorch build matching your system. For a source checkout run

```bash
git clone --branch v1.2.0 https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python verify.py
python smoke_test.py
python -m molsol.cli --mode compact --smiles "O=c1ccc2ccccc2o1"
```

The GitHub release ZIP already includes the model files. Extract it into a fresh folder, install the Python dependencies and skip the download step. To check an existing installation without accessing the network, run `python download_model.py --check`.

The 43 model files occupy about 595 MiB. The SHA-256 manifest checks all checkpoints, the labeled reference tables and calibration files. Set `MOLASTRIA_MODEL_DIR` to use a custom location. The default is `.models/` for GitHub and the repository root for a full Hugging Face snapshot. No account is needed to download the public model.

```python
from molsol.predict import Predictor

model = Predictor(device="auto", continuation="1.2")
row = model.predict("O=c1ccc2ccccc2o1", mode="compact")
if "error" in row:
    raise ValueError(row["message"])
print(row["logS"], row["lower90"], row["upper90"])
print(row["neighbors"][0], row["warnings"])
```

| Mode | What runs | Coumarin logS |
|---|---|---:|
| `--mode compact` | 1.2 trees, spatial kernel and fusion networks, separately calibrated | −1.620 |
| `--mode precision` | All four 1.2 branches, with the 1.1 prediction for comparison | −1.795 |
| `--version 1.1` | Original 1.1 precision path | −1.841 |
| `--version 1.0` or `--original` | Original 1.0 precision path | See the parent record |
| `--mode fast` | 1.0 2D model, without conformer generation | −2.001 |

Start with **compact** on CPU. The default precision path evaluates both reference contexts and may take minutes. Its CPU implementation splits independent feature groups, rows and attention queries while retaining every training key and value. GPU and bounded CPU predictions agreed to within 0.00001 logS on 11 checked inputs. In a local RTX 2080 run, a repeated compact batch of six took about 0.47 s. Performance depends on hardware, input and warm-up.

```bash
python -m molsol.cli --mode compact --csv examples.csv --out estimates.csv
python -m molsol.cli --version 1.1 --smiles "O=c1ccc2ccccc2o1"
python smoke_test.py --full
```

Use a CSV with a `SMILES` column and optional `id`. Choose a new output filename. Status 2 indicates a partial batch with at least one rejected row. `in_training` reports a connectivity match. A matching fingerprint alone does not establish identity. For ChEMBL references use `nearest_activity_ids` and `nearest_assays`. `parent_logS` is the precision 1.1 result returned alongside precision 1.2.

### Desktop

For the Chinese desktop interface, install `PySide6-Essentials==6.12.1` and run `python -m molsol.desktop`. Windows users can use the [pinned environment](requirements-win.txt) and the bundled launchers after creating a local `.venv`. The [Apple Silicon setup](docs/APPLE.md) retains the macOS launcher and explicit Metal option. In MPS mode both TabICL contexts stay on CPU. The 1.2 numerics were tested on Windows CPU and CUDA. The native Mac build was not retested for 1.2.

For the Windows CUDA environment, run the following in the extracted app folder or source checkout. In a source checkout, also run the downloader from that environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
```

![Chinese desktop interface showing a saved coumarin example, interval, device selector and three similar measured structures.](docs/figures/desktop-1.2.png)

## Architecture

One canonical molecule supplies 121 RDKit descriptors, 2,048 Morgan bits, a 2,048-dimensional CheMeleon graph vector and a 720-dimensional Monroe conformer embedding. The point estimate combines four outputs in log space.

| Branch | 1.2 computation | Outer weight |
|---|---|---:|
| CatBoost | Mean of two continued ensembles with 5,140 and 4,910 trees. Each takes 121 descriptors and 414 fingerprint bits. | 0.176394 |
| Spatial kernel | Fixed physical trend and 15,724 updated dual coefficients. The joint kernel uses Tanimoto similarity plus linear and rational-quadratic terms. | 0.253531 |
| Gated fusion | Two continued networks with eight shared-weight members each. Input width 2,889, then 256 → 192 → 128. | 0.241408 |
| TabICLv2 | 37 descriptors plus two sets of 24 principal components. Eight inference views over 15,724 labeled rows. | 0.328668 |

The development search selected full transfer, so `transfer_weight` is 1. The structural classifier selects the interval calibration group only. It does not predict confidence. Compact mode renormalizes the first three coefficients and has its own calibration. The 1.0 fast model is unchanged.

### Parameter inventory

The two updated fusion networks account for **1,866,402** trainable parameters. The graph encoders and TabICLv2 weights remained frozen. Precision uses 97,766,990 neural parameters for its 1.2 point estimate. Counting the two additional 1.1 networks evaluated for comparison raises the unique total per call to 99,633,392. This excludes buffers, trees, kernel coefficients and labeled context data.

[Tensor shapes](docs/parameters/tensors.csv) · [Array dimensions](docs/parameters/arrays.csv) · [Tree inventory](docs/parameters/trees.csv) · [Features](docs/parameters/features.csv) · [Morgan bits](docs/parameters/morgan.csv) · [Per-layer updates](results/network_change.csv) · [Exact configuration](docs/parameters/inventory.json)

### Worked prediction

For coumarin, the four estimates are −2.043, −1.521, −1.415 and −2.152 logS. Their weighted sum is **−1.795**, about 16.0 mmol/L. The interval spans **−3.319 to −0.271** logS. Its width illustrates why a screening estimate needs experimental confirmation. Inspect the [forward trace](docs/parameters/coumarin-1.2.json) or run `python tools/trace_prediction.py`.

## Training and evaluation

After structure and protocol checks, 9,851 additional measurements yielded 9,628 new fitting structures. They joined 4,923 AqSolDBc and 1,173 EPA S1 records. No historical holdout gained a new training match by connectivity. The fresh panels were also checked against stereo-stripped canonical tautomers. Prior unseen scaffolds were protected.

The fusion training loaded both 1.1 checkpoints exactly, reset AdamW and replayed the historical labels alongside new observations. The selected run used epoch 36 of 62. The outer weights stayed fixed. Selection used 260 EPA and 1,428 ChEMBL development structures. A further 219 and 1,429, respectively, calibrated intervals. Development data were used for model selection and should not be read as blind performance.

| Panel | n | 1.1 MAE | 1.2 MAE | Compact MAE | 1.2 coverage |
|---|---:|---:|---:|---:|---:|
| Recent papers | 1,718 | 0.8741 | 0.6850 | 0.6921 | 89.6% |
| AstraZeneca | 1,582 | 0.8200 | 0.6470 | 0.6482 | 90.3% |
| New pure water | 53 | 0.9911 | 0.8829 | 0.9024 | 79.2% |
| EPA S2 | 605 | 0.7650 | 0.7697 | 0.7758 | 87.3% |
| AqSolDBc | 483 | 0.5973 | 0.5976 | 0.5952 | 93.8% |
| OChem | 968 | 0.8355 | 0.8319 | 0.8494 | 85.6% |
| BigSolDB 2.1 | 373 | 0.8924 | 0.8619 | 0.8755 | 83.4% |
| SolCbio3 | 874 | 0.7318 | 0.8049 | 0.8155 | 82.3% |

The primary panel has 1,674 unseen-scaffold molecules. On this subset MAE changed from 0.873 to 0.686. Across all 1,718, the paired 95% interval for the MAE change was [−0.231, −0.149] by scaffold and [−0.254, −0.126] by document. Errors above two log units fell from 116 to 56. The final R² was only 0.116. A predictor fixed at the new training median scored 0.760 MAE.

**Important limitations.** In a post-hoc group of 80 molecules with measured logS ≤ −6, 1.2 overestimated all 80. MAE increased from 1.286 to 1.774. The pure-water check included only 53 molecules, with 42 covered by the nominal 90% interval. No clear overall improvement was demonstrated on EPA S2. For intrinsic solubility, 1.1 performed better on the SolCbio3 comparison. Do not infer a uniform improvement across chemical space.

Only the recent literature, AstraZeneca and new pure-water panels are new holdouts for this update. Dates are publication years. The upstream encoders may have seen some structures. Panels may overlap, so results are reported separately. Twenty-one of 15,859 candidate structures failed 3D processing, including two recent holdouts. Both versions were scored on the same eligible molecules. Bootstrap intervals use 10,000 paired scaffold resamples.

[Methods and evaluation](docs/CONTINUATION-1.2.md) · [Results](results/metrics.csv) · [Paired statistics](results/paired.json) · [Compact scores](results/compact.csv) · [Calibration](results/calibration.json) · [Training source](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/tree/main/research) · [Parameter checks](results/parameters.json)

## Scope and data

Supply one net-neutral carbon-containing molecule with 3–70 heavy atoms. Supported elements are H, B, C, N, O, F, Si, P, S, Cl, Br and I. Isotopes, radicals, salts and mixtures are excluded. Compact and precision require a converged 3D conformer. A SMILES string cannot specify experimental pH, solid form or temperature. Of the new fit structures, 7,696 had buffer or pH annotations and 1,932 had an aqueous description without those annotations.

The distribution includes **15,724 labeled inference references**. ChEMBL-derived tables use [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Review [data and model credits](ATTRIBUTION.md) before reuse. Raw source workbooks, per-molecule holdout tables and private caches are excluded.

**Earlier technical material** · [1.1 encoders](docs/ENCODERS.md) · [1.1 training](docs/TRAINING.md) · [1.1 evaluation](docs/EVALUATION.md) · [1.1 model](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.1)
