# MolAstria Chemical AI

**[简体中文](README.zh-CN.md)** · [Apple Silicon guide](docs/APPLE.md) · [Model on Hugging Face](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI) · [Parameters](docs/parameters/inventory.json) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [Attribution](ATTRIBUTION.md)

MolAstria estimates **aqueous solubility near room temperature** from a single SMILES string. It returns the predicted concentration, a calibrated prediction interval, the three closest measured references and a breakdown of the ensemble. Run it locally through Python, the CLI or a Chinese desktop app.

**Release 1.1** continues the 1.0 precision checkpoint. On 605 held-out EPA structures, mean absolute error fell from **0.819 to 0.765 logS**. For the 250 molecules with scaffolds absent from fitting, MAE was **0.875**. A one-unit error in logS means a tenfold concentration error.

[Run locally](#run-locally) · [Architecture](#architecture) · [Fusion layers](#fusion-layers) · [Parameter inventory](#parameter-inventory) · [Worked prediction](#worked-prediction) · [Training](#training-and-continuation) · [Evaluation](#evaluation) · [Limits](#scope-and-limitations)

## Run locally

Use a fresh **Python 3.12** environment. The download takes **530.43 MiB** across 34 assets, plus the Python dependencies. The script downloads from a [fixed revision](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/c2c478ba80786e6db2f58e948cabc28afb2074fc) without a token and checks every byte count and SHA-256 against [model-files.json](model-files.json). Predictions run offline after setup.

```bash
git clone https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python smoke_test.py
python -m molsol.cli --smiles "O=c1ccc2ccccc2o1"
```

The tested system used Windows x64, an RTX 2080, PyTorch 2.13.0 with CUDA 12.6 and RDKit 2026.09.1. For that setup substitute [requirements-win.txt](requirements-win.txt). On **Apple Silicon Macs (macOS 14+, arm64)**, use [requirements-macos-arm64.txt](requirements-macos-arm64.txt) or run `./macos/setup_mac.sh` to set up `.venv`, verify the models and build `dist/MolAstria.app`; see [Apple platform guide](docs/APPLE.md) for verified M2 benchmarks, Metal/MPS routing and limitations. Linux remains unverified. Startup checks the exact RDKit version and feature order. The smoke test covers the precision and fast results for coumarin and rejection of a salt.

| Route | How to select | Use case | Coumarin logS |
|---|---|---|---:|
| Precision 1.1 | Default | Four branches with one 3D conformer | −1.841 |
| Fast 1.0 | `--mode fast --device cpu` | Batches without conformer generation | −2.001 |
| Precision 1.0 | `--original` | Comparison with the parent model | −1.903 |

```python
from molsol.predict import Predictor

model = Predictor(device="auto")
result = model.predict("O=c1ccc2ccccc2o1", mode="precision")
if "error" in result:
    raise ValueError(result["message"])
print(result["logS"], result["lower90"], result["upper90"])
print(result["mg_L"], result["components"], result["warnings"])
```

<details>
<summary><b>CSV, desktop app, device selection and common errors</b></summary>

```bash
python -m molsol.cli --mode fast --device cpu --csv examples.csv --out estimates.csv
python -m molsol.cli --original --smiles "O=c1ccc2ccccc2o1"
python download_model.py --check
```

- Use the [example CSV](examples.csv) as a template. UTF-8 input needs `SMILES` and may include `id`. Results keep input order and add estimates, units, interval endpoints, domain flags and nearest-reference information. Existing output files are protected. Exit 2 indicates at least one invalid record. See [CLI schema](molsol/cli.py).
- Install `PySide6-Essentials==6.12.1` for the optional desktop app. Run `python -m molsol.desktop` in a graphical session. This dependency is already in the Windows list.
- Reuse a predictor with `model.predict_many(smiles, mode="fast")`. Set `continuation=False` on initialization to compare original precision outputs. Queries are chunked at 48, with Monroe sub-batches up to 24. Auto selects CUDA only above 4 GiB of reported free VRAM, with PyTorch's allocator limited to 64% of total VRAM. On Apple Silicon, `auto` defaults to CPU (tuned thread count) for latency and numerical parity; explicit `--device mps` runs CheMeleon, Monroe, fusion and fast-mode neural layers on Metal while keeping TabICLv2 on CPU (see [docs/APPLE.md](docs/APPLE.md)). If you run out of memory, retry explicitly on CPU or reduce the number of queries. CPU precision inference can be slow.
- A `3d_failed` result means geometry preparation failed or did not converge. Fast mode is a separate 2D estimate. A `multiple_fragments` or `net_charge` error calls for checking the intended chemical form. Removing counterions or changing charge can change the measured endpoint.

</details>

## Architecture

Each branch receives the same canonical molecule. The branches differ in **what they compare**. The tree path tests descriptor and substructure thresholds, the kernel path compares the molecule with fitted structures, the neural path learns corrections to a property trend, and TabICLv2 conditions on labeled examples. All four predict logS.

![Four-branch architecture with feature widths, weights, separate calibration and nearest-neighbor lookup](docs/figures/architecture-en.png)

| Branch and source | Input for one molecule | How it produces one estimate | Outer weight |
|---|---|---|---:|
| [Hybrid trees](second/engine.py) | 121 descriptors + 414 Morgan bits | Average two continued CatBoost regressors, 1,190 and 960 trees | 0.1763940513 |
| [Spatial kernel](molsol/kernel.py) | 121 descriptors, 2,048 Morgan bits, 720 Monroe channels | Linear mean plus a kernel expansion over 6,096 references | 0.2535309256 |
| [Fusion](molsol/fusion.py) + [gate](second/continue_train.py) | 121 + 2,048 + 720 = 2,889 | Mean of eight shared-weight members for each of two seeds | 0.2414075127 |
| [TabICLv2](second/engine.py) | 37 descriptors + 24 + 24 principal components = 85 | Mean prediction across 16 transformed inference views of one checkpoint | 0.3286675104 |

**What changed in 1.1.** The four coefficients stayed fixed. The two networks, trained with different seeds, resumed from 1.0 with a zero-initialized correction. The trees retained their original prefixes, the kernel system absorbed new rows, and TabICLv2 received a larger context. This makes it possible to compare the effects of each update while holding the outer mixture constant.

### Two graph encoders

![Coumarin through the 2D directed-bond network and the 3D GRIT encoder](docs/figures/encoders-en.png)

| Symbol | Representation | Construction |
|---|---|---|
| D | 121 floats | 94 RDKit descriptors, 15 SMARTS counts and 12 derived features |
| B | 2,048 bits | Binary radius-2 Morgan fingerprint without chirality, packed in 256 bytes |
| H | 2,048 floats | CheMeleon. Project 72 atom + 14 bond features, apply five shared updates excluding the reverse edge, then mean-pool atom states |
| R | 720 floats | Monroe. Explicit hydrogens, one force-field conformer, 16-step random walks, 32 radial bases, ten 10-head GRIT layers and graph pooling |

The atom counts differ because Monroe adds explicit hydrogens. Geometry uses ETKDGv3 seeds 2026 and 2027, then distance-geometry retries 2028 and 2029 if needed. The force field is MMFF94s, with UFF when parameters are unavailable. [Encoder internals and tensor shapes](docs/ENCODERS.md) · [Ordered feature dictionary](docs/parameters/features.csv)

### Trees, kernels and context

- **Trees.** A bit must occur in at least 50 original fit structures to enter the 535-column matrix. The two seeds are 7 and 71, with maximum depths 6 and 8. Each regressor gained 240 trees. Actual depths vary. The 2,150 prediction trees have 320,808 leaf slots in total. The independent error-scale model adds 160 depth-4 trees.
- **Kernel.** The mean uses an intercept, MolLogP, MolWt, rotatable bonds and aromatic fraction. The kernel adds a constant, Morgan Tanimoto similarity and linear plus rational-quadratic terms on standardized descriptors, the graph embedding and ten selected physical features. The original 4,923 rows use a diagonal penalty of 0.15 and the 1,173 additions use 0.23. A Schur complement updates the coefficients while holding the fitted transforms and mean fixed. [Full equations](docs/TRAINING.md)
- **Context.** A separate 24-component PCA projection compresses each graph representation. TabICLv2 operates on a 6,096 × 85 reference matrix, its labels and the query. It has three column blocks, three row blocks and twelve in-context blocks, all with eight heads. Four 128-dimensional row tokens form a 512-dimensional vector. The checkpoint's 999 quantiles support the branch prediction. The published interval comes from a separate calibration step.

## Fusion layers

![Two parallel paths inside the neural fusion branch, showing parameter counts, gating and member pooling](docs/figures/fusion-en.png)

A single seed model shares three weight matrices among eight members. For member $j$, each layer takes the form

$$
z'_j = r_j \odot W(\ell_j \odot z_j) + b_j .
$$

The input and output multipliers and bias vary by member. The shared matrix carries most of the parameters. With input width $i$ and output width $o$, this gives $io + 8(i + 2o)$ scalars for one layer. SiLU and dropout follow each projection. Dropout is off at inference.

| One seed | Dimensions | Parameters |
|---|---|---:|
| Shared layer 1 | 2,889 → 256, dropout 0.18 | 766,792 |
| Shared layer 2 | 256 → 192, dropout 0.15 | 54,272 |
| Shared layer 3 | 192 → 128, dropout 0.10 | 28,160 |
| Member readouts | 8 × (128 weights + bias) | 1,032 |
| **Parent network** | 8 scalar outputs, plus a fixed linear trend | **850,256** |
| Descriptor and geometry projections | 121 → 80 and 720 → 80 | 9,760 + 57,680 |
| Gate | 160 → 80, sigmoid | 12,880 |
| Correction | 80 → 32 → 1, dropout 0.15 | 2,592 + 33 |
| **Added parameters** | One correction broadcast to eight outputs | **82,945** |
| **Continued network** | One per seed, 97 and 347 | **933,201** |

The trunk consumes standardized, clipped D, H and R with block gains 2.5, 0.58 and 1. The adapter uses D and R before those gains. For projected vectors $a,b$ the gate computes $g=\sigma(W_g[a,b]+b_g)$ and mixes $a\odot g + b\odot(1-g)$. A scalar readout $u$ supplies $3\tanh(u/3)$ to every member. Its output layer starts at zero, preserving the parent function at initialization. The bound applies to the correction alone. The trunk can still change during fine-tuning.

## Parameter inventory

**97,766,990 neural parameters** participate in the 1.1 precision path. Of these, **1,866,402** belong to the two fusion networks optimized during continuation. The other 95,900,588 belong to fixed pretrained networks. This count excludes buffers, unused upstream heads, tree splits and leaves, kernel coefficients, projection matrices and reference rows.

| Neural module | Precision 1.1 | Precision 1.0 | Fast 1.0 |
|---|---:|---:|---:|
| Frozen CheMeleon | 8,714,240 | 8,714,240 | 8,714,240 |
| Monroe encoder | 58,641,357 | 58,641,357 | — |
| TabICLv2 | 28,544,991 | 28,544,991 | — |
| Two fusion networks | 1,866,402 | 1,700,512 | — |
| Four frozen-feature readouts | — | — | 1,772,780 |
| Separately fine-tuned residual network | — | — | 9,157,435 |
| **Total per route** | **97,766,990** | **97,601,100** | **19,644,455** |

Fast mode keeps five 1.0 branches. Their weights are 0.293610 for hybrid trees, 0.111390 for residual trees, 0.401917 for the 2D kernel, 0.060491 for the frozen-feature readouts and 0.132592 for the fine-tuned residual graph model. It skips 3D geometry, Monroe and TabICLv2.

| Inspect the actual release | Contents |
|---|---|
| [Inventory JSON](docs/parameters/inventory.json) | Checkpoint configs, per-route totals, CatBoost metadata, full-precision weights and interval constants |
| [987 tensor entries](docs/parameters/tensors.csv) | File, key, shape, dtype, scalar count and role, including buffers and unused heads |
| [40 array entries](docs/parameters/arrays.csv) | Kernel, PCA, normalization and reference matrix shapes with small coefficient vectors |
| [5,810 trees](docs/parameters/trees.csv) | Per-tree depth, leaf slots and training stage across **all** stored ensembles |
| [121 features](docs/parameters/features.csv) · [414 fingerprint bits](docs/parameters/morgan.csv) | Zero-based feature ordering, SMARTS, branch membership and bit indices |
| [36 epochs × 2 runs](docs/parameters/continuation.csv) | Original development traces and selected checkpoints |

The [inventory guide](docs/parameters/README.md) maps every checkpoint to its role. Verify the inventories locally after downloading the assets. Use a new directory outside the checkout to export all scalar values of a checkpoint. The same tool can export a CatBoost file as JSON with thresholds and leaf values or unpack a NumPy archive.

```bash
python tools/inspect_release.py
python tools/inspect_release.py --export tuned/gated_97.pt ../gated-97-values
python tools/inspect_release.py --export tuned/hybrid_7.cbm ../hybrid-7-values
```

## Worked prediction

![Coumarin with a predicted logS of −1.841 and nominal interval from −3.294 to −0.388](coumarin-en.png)

For coumarin, `O=c1ccc2ccccc2o1`, the reference bank contains the scaffold but no identical connectivity. The saved [example output](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/blob/c2c478ba80786e6db2f58e948cabc28afb2074fc/results/example.json) lets you trace the point prediction.

| Branch | Estimate in logS | Weighted term |
|---|---:|---:|
| Hybrid trees | −2.224083 | −0.392315 |
| Spatial kernel | −1.583517 | −0.401471 |
| Fusion | −1.309369 | −0.316091 |
| TabICLv2 | −2.224866 | −0.731241 |
| **Sum of weighted terms** | | **−1.841118** |

Combining in log space gives a weighted geometric mean of the concentrations. Here $10^{-1.841118}$ mol/L is about **14.4 mmol/L** or **2,107 mg/L** at 146.145 g/mol. These are model estimates.

<details>
<summary><b>Trace the gate and all 16 member outputs</b></summary>

These values come from a [separate forward trace](docs/parameters/coumarin.json). The first column of predictions uses the updated 1.1 trunk with its correction removed. That trunk has changed since the 1.0 checkpoint.

| Seed | Updated trunk mean | Shared correction | Mean over 8 corrected outputs |
|---:|---:|---:|---:|
| 97 | −1.610832 | +0.453158 | −1.157674 |
| 347 | −1.527673 | +0.066610 | −1.461063 |

Averaging the last column gives −1.309369 for the fusion branch. With all other computations fixed, the correction shifts this molecule's final estimate by about +0.062738 logS. This arithmetic difference measures neither causal importance nor accuracy gain.

Run `python tools/trace_prediction.py` to inspect tensor shapes, all member outputs, both tree estimates, the kernel expansion and the interval calculation. Floating-point reductions can change the last digits across devices.

</details>

### Why the interval is wide

The [scale model](molsol/stack.py) uses 15 chemical descriptors, maximum Tanimoto similarity, the combined estimate, and the unweighted population standard deviation and range of the four predictions. It blends its output $g$ with the original precision stack's out-of-fold MAE.

$$
s = \operatorname{clip}(0.7g + 0.3\times0.6204340843, 0.25, 1.8), \qquad I_{90}=[\hat y-qs,\hat y+qs].
$$

The 219 calibration structures span 106 groups. The larger of the molecule-level and scaffold-weighted multipliers is $q=\max(2.218964,2.436738)$. For coumarin, $s=0.596191$ and the half-width is 1.452763 log units. The implied concentration range is roughly **0.51 to 409 mmol/L**. That is why reporting a single concentration to several decimal places would be misleading.

## Training and continuation

![Two 36-epoch runs with selected checkpoints at 20 and 34. The other three branches remained fixed during this comparison.](docs/figures/continuation-en.png)

1. **Parent fit.** Of 8,047 AqSolDBc entries, 5,942 passed the structure rules. Allocate 4,923 to fitting, 536 to calibration and 483 to the internal test. Fit the outer weights using five-fold predictions on 1,652 molecules, keeping 3,271 common-scaffold or acyclic examples as training background.
2. **New labels.** Filter 10,207 EPA entries to 2,478 unique eligible connectivity keys. Reserve 605 S2 structures for testing. S1 contributes 1,173 usable learning cases, 260 development cases and 219 calibration cases. Set aside 220 protected structures and one case lacking force-field parameters.
3. **Continue.** Warm-start both fusion networks with a fresh AdamW optimizer. Each of 12 steps per epoch uses new cases and 128 replay cases. The loss combines new-case SmoothL1, replay SmoothL1 weighted by 0.62, and a parent-retention penalty weighted by 0.28. Choose the checkpoint minimizing development MAE + 0.2 × RMSE. The gated run selected epoch 34 of 36.
4. **Lock.** Freeze the point predictor before interval calibration and S2 scoring. Development results influence selection. The paired test gives the release comparison.

The [training appendix](docs/TRAINING.md) specifies the split algorithm, optimization schedules, normalization, residual penalties, kernel update equations, model-selection objective and quantile rules. This repository ships an inference implementation. Exact end-to-end retraining also needs the original training pipeline, data and fold-level artifacts.

## Evaluation

| Same 605 EPA S2 molecules | 1.0 precision | 1.1 precision |
|---|---:|---:|
| MAE in logS | 0.819 | **0.765** |
| RMSE in logS | 1.170 | **1.119** |
| R² | 0.701 | **0.727** |
| MAE on 250 molecules with unseen scaffolds | 0.923 | **0.875** |
| Within a factor of 10 | 430 | 452 |
| Covered by the nominal 90% interval | 88.9% | 88.9% |
| Errors above a factor of 100 | 46 | 47 |

![Paired MAE changes across six overlapping subsets, with 95 percent scaffold bootstrap intervals](docs/figures/paired-en.png)

**What improved.** 344 of 605 errors fell. Overall MAE dropped 6.59%, with a paired difference of −0.054 logS and a 95% interval of [−0.076, −0.024]. Coverage on unseen scaffolds was 87.6%. Extreme errors persisted.

**What the ablation supports.** Updating only the original fusion branch gave 0.80087 MAE with plain fine-tuning and 0.79581 with the gate. After updating the other three branches, the same comparison was **0.76514 versus 0.76495**. That small gap does not justify attributing the full improvement to gating.

[Split audit and worked failure case](docs/EVALUATION.md) · [All paired metrics](results/comparison.json) · [Legacy-panel checks](results/retention.json)

## Scope and limitations

- Supply one carbon-containing molecule with net charge zero, 3–70 heavy atoms and elements from H, B, C, N, O, F, Si, P, S, Cl, Br and I. Salts, mixtures, isotope labels and radicals fall outside scope.
- The model cannot resolve pH, temperature, crystal form or the ionization equilibrium for a particular experiment. More than 75% of the original EPA compilation lacks temperature metadata. Distinct connectivity does not guarantee independent laboratory provenance or absence from pretraining.
- `in_training` uses connectivity, `known_scaffold` uses the nonchiral Murcko scaffold, and `max_tanimoto` uses fingerprint overlap. A fingerprint match of 1 can occur for different molecules. Neighbor labels provide context. The nearest label is never substituted for the prediction.
- Use experimental measurements to confirm decisions that depend on exact concentrations. The nominal interval is a population calibration target. A single molecule can fall far outside it.

The [Hugging Face snapshot](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI) includes the 6,096 labeled references and fitted arrays. GitHub contains the inference code, checksums and aggregate evidence. Consult [credits and upstream terms](ATTRIBUTION.md) before redistribution.
