# MolAstria Chemical AI 1.4.0

[GitHub release](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.4.0) · [Windows x64](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-Windows-x64.zip) · [Graph Python](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-Graph.zip) · [Full Python](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-Full.zip) · [Hugging Face weights](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.4.0) · [Download report](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-validation.zh-CN.html)

[简体中文](README.zh-CN.md) · [Interactive report in Chinese](results/report-1.4.html) · [Training and audit](research/v14/README.md) · [Model inventory](results/v14/inventory.json) · [Attribution](ATTRIBUTION.md) · [1.3 guide](README-1.3.md)

<a href="https://github.com/FelixJiashengFu/MolAstria-Chemical-AI#start-of-content" title="Open the repository and select Star at the top right"><img src=".github/star.svg" width="192" height="36" alt="Star on GitHub · MolAstria-Chemical-AI"></a>

Estimate aqueous solubility from SMILES on your own computer. Version 1.4 adds a pH 7.4 assay screen, water temperature trends and a separate view for literature measurements with unspecified buffer conditions. The 1.3 graph model remains available for comparison.

![Local Chinese desktop showing the six conventional endpoints](docs/figures/desktop-1.4.png)

## Install 1.4.0

**Windows x64.** Extract the complete portable archive and open `Open MolAstria.cmd`. The CPU build includes an isolated Python runtime. Use `Check.cmd` to verify the files and run the offline tests. The Windows distribution is unsigned. [Runtime notices and corresponding library sources](tools/portable/README.md) cover the replaceable Qt, PySide6, Shiboken6 and Cairo libraries.

**Python 3.12.** Use the graph archive for the latest model or the full archive for the additional 1.0–1.2 comparisons. The graph runtime requires a compatible PyTorch build. PySide6 is needed only for the desktop. Run the following commands from the extracted directory.

```sh
python -m pip install -r requirements-graph.txt
python -m pip install PySide6-Essentials==6.12.1
python verify.py
python smoke_test.py --device cpu
python start_desktop.py
```

The packaged downloads include the weights. Keep the supplied `.models/v14` directory alongside `.models/v13` and the encoder. For a source checkout, run `python -m pip install huggingface-hub==2.8.0` and `python download_model.py` before verification. It downloads missing or changed assets from the [1.4 model snapshot](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.4.0) without requiring an account. Use `python download_model.py --check` for an offline check. The two manifests are [parent](model-files.json) and [1.4 extension](model-files-1.4.json). The application uses no network services during prediction.

## Choose the right output

**Conventional aqueous estimates** are in log₁₀(mol/L), mol/L and mg/L. Each comes with a nominal 90% interval and three measurement-matched experimental neighbors. `--endpoint all` gives six conventional estimates per molecule. The separate screen and temperature tasks have their own outputs.

| Endpoint | Use |
|---|---|
| `auto` | General aqueous estimate combining conventional, literature and buffer measurements. Its weights describe the archive and cannot identify actual test conditions. |
| `water` | Conventional, heterogeneous water measurements. Uses the 1.3 estimate. |
| `literature` | Experimental view of ChEMBL aqueous measurements without an explicit buffer label. This group can include multiple media. |
| `buffer` | Near-neutral or buffered experiments without assuming an exact pH. |
| `intrinsic` | Intrinsic S₀ for the un-ionized form with the 1.3 paired-transfer correction. |
| `kinetic` | Protocol-dependent kinetic solubility. |

```sh
python -m molsol.cli --smiles "CC(=O)Nc1ccc(O)cc1" --endpoint all
python -m molsol.cli --csv examples.csv --endpoint buffer --target-mg-l 10 --out buffer.csv
python -m molsol.cli --version 1.3 --smiles "O=c1ccc2ccccc2o1"
```

**pH 7.4 screening.** `--screen-74` or `--endpoint screen74` predicts probabilities of meeting 1, 10 or 30 mg/L in the [PubChem AID 1996](https://pubchem.ncbi.nlm.nih.gov/bioassay/1996) protocol. This view requires nitrogen. Out-of-range targets return null in JSON and an empty cell in CSV. `q` is log₁₀ of the concentration in µmol/L after clipping to 3–140. `clipped_uM` and its bounds describe the clipped reading. The true concentration can exceed these limits. Use the conventional endpoints for unrestricted logS.

```sh
python -m molsol.cli --screen-74 --smiles "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
python -m molsol.cli --endpoint screen74 --csv examples/screen74.csv --out my-screen.csv
```

**Temperature response.** Request a pure-water trend within 10–60 °C. A single measured point uses the population slope in inverse kelvin. With two measurements at least 10 °C apart, the curve follows their secant in inverse temperature. Use the same molecule, solid form and experimental conditions. In the evaluation the first reference was within 5 °C of room temperature. The illustrative values below should be replaced with your own measurements.

```sh
python -m molsol.cli --smiles "CC(=O)Nc1ccc(O)cc1" --temperature-c 10 25 37 60
python -m molsol.cli --smiles "CC(=O)Nc1ccc(O)cc1" --temperature-c 20 25 37 45 55 --reference-c 25 --reference-logs -2.0 --second-c 45 --second-logs -1.58 --out curve.csv
```

The first command assumes the conventional water prediction at 25 °C. Its absolute interval is wide. With reference data the interval excludes reference measurement error. To use one measured point omit both `--second-` options. A measured reference must belong to a single molecule. In Windows portable builds substitute `Predict.cmd` for `python -m molsol.cli`.

## Python

```python
from molsol.predict import Predictor

model = Predictor.latest(device="cpu")
s = "CC(=O)Nc1ccc(O)cc1"
print(model.profile(s)["buffer"]["logS"])
print(model.screen74(s)["p_ge_10_mg_L"])
print(model.temperature(s, [25, 37, 45], reference_logs=-2.0)["points"])
```

`Predictor(continuation="1.4")` and `Predictor.latest()` both select 1.4. For older scripts, bare `Predictor()` in the full package keeps the original 1.2 behavior. Graph-only packages default to 1.4. See the [previous guide](README-1.3.md) for single-acid or single-base pH scenarios, measured melting point and neutral logP inputs, and calibration against a separate experiment. Local calibration accepts a minimum of 12 distinct [same-endpoint observations](examples/measured-template.csv) and checks for overlap with training, development and calibration structures. The assay screen and temperature curves are separate tasks.

## Validation

| Held-out comparison | Size | Baseline | 1.4 |
|---|---:|---:|---:|
| AID 1996, AUROC for ≥10 mg/L | 4,368 | 0.838 | **0.925** |
| External NCATS, AUROC for ≥10 mg/L | 2,239 scorable | 0.856 | **0.886** |
| Clipped response MAE, AID 1996 | 4,368 | 0.351 | **0.224** |
| Change MAE, one reference | 435 molecules | 0.255 | **0.100** |
| Change MAE, two references | 435 molecules | 0.087 | **0.028** |

Screening baselines use the 1.3 kinetic model with units converted to the target. The one-reference comparison uses no change in solubility as the baseline. The two-reference comparison uses the one-point estimate on the same remaining temperatures. Only 14 independent molecules were available for calibration of temperature intervals. Without a measurement the absolute MAE was 0.926 logS and the average interval spanned 9.67 units.

The 1.4 ensemble includes six continued networks, six assay-only networks and a center-logit adjustment. Matched initialization controls did not establish an advantage for prior weights alone. The clipped-response interval covered 92.5% in the held-out source and 86.1% on external data. Probability calibration shifted, especially at 1 mg/L. On the 1,718-row retrospective literature panel, automatic MAE changed from 0.694 to 0.696. For 356 measurements with unspecified conditions, the experimental literature view had MAE 0.840 versus 0.789 for the old automatic estimate. Very low solubility can still be overpredicted.

[Thresholds and calibration](results/v14/thresholds.csv) · [Paired scaffold intervals](results/v14/auc_ci.csv) · [Temperature series](results/v14/temperature.csv) · [Conventional endpoints](results/v14/traditional.csv) · [Limits](results/v14/limits.csv)

Research screening only. The accepted domain is a single net-neutral organic molecule of 3–70 heavy atoms. Supported elements are H, B, C, N, O, F, Si, P, S, Cl, Br and I. Salts, disconnected mixtures, radicals and isotope-labeled structures return explicit errors. Suspected pH dependence, sparse support and extreme concentrations warrant experimental review.
