# MolAstria 1.1 evaluation

> This appendix documents the 1.1 parent. See [1.2 methods and validation](CONTINUATION-1.2.md) for the current version.

[English guide](../README.md) · [简体中文指南](../README.zh-CN.md) · [中文评估](EVALUATION.zh-CN.md) · [Data and model credits](../ATTRIBUTION.md)

**What changed for a molecule the model had never seen during fitting?** On 605 held-out EPA structures, precision mode reduced mean absolute error (MAE) by **6.59%**. The absolute error fell for 344 molecules. Errors exceeding a factor of 100 in concentration rose from 46 to 47. The update improves average screening performance, but large individual misses remain possible.

![Paired scaffold bootstrap intervals](figures/paired-en.png)

## How the test was built

The [EPA workbook](https://doi.org/10.23719/1528708) contains 7,655 S1 rows and 2,552 S2 rows. We used `Standardized_SMILES` for structure and `median_WS` for the experimental endpoint, log₁₀[S / (mol·L⁻¹)]. No predicted solubility columns entered the model.

1. Apply the [molecular scope](../README.md#scope-and-limitations) and canonicalize the structure. Exclude matches to any earlier evaluation or fitting partition and to parseable structures in the original AqSolDBc and OChem files, using the first 14 characters of the InChIKey.
2. Group by connectivity. Exclude one ambiguous key with multiple distinct molecular graphs. If a key occurs in S2, reserve it for testing and use only S2 values for its median. These filters leave **2,478** distinct keys.
3. Keep all 605 eligible S2 structures. Protect S1 scaffolds from the earlier internal holdout and calibration partitions, plus S1 records sharing a new S2 scaffold. Split the remaining S1 pool by a deterministic hash of the scaffold for new families or connectivity for familiar ones.

| Partition | Structures | Role |
|---|---:|---|
| S1 learning | 1,174 | One lacked force-field parameters. The other 1,173 joined 4,923 original fitting structures |
| S1 development | 260 | Select the network, checkpoint and TabICLv2 inference ensemble size |
| S1 calibration | 219 | Update the prediction interval multiplier only |
| S1 protected | 220 | Excluded from fitting and scoring |
| S2 test | 605 | Compare both locked precision models on identical molecules |

Version 1.1 retained the four outer weights. Development MAE plus 0.2 times RMSE selected epoch 34 of the gated network. The update also extended the trees, kernel regression and reference context. The comparison measures their combined effect. Fast mode remains at 1.0.

## Paired results

| EPA S2 subset | Molecules | Scaffold groups | MAE 1.0 → 1.1 | Change in MAE and 95% interval | 1.1 coverage |
|---|---:|---:|---:|---:|---:|
| All | 605 | 288 | 0.819 → 0.765 | −0.054 [−0.076, −0.024] | 88.9% |
| Unseen in fitting | 250 | 225 | 0.923 → 0.875 | −0.047 [−0.084, −0.011] | 87.6% |
| Familiar in fitting | 355 | 63 | 0.746 → 0.687 | −0.058 [−0.082, −0.012] | 89.9% |

Each change is the mean paired difference in absolute logS error, computed before rounding. The intervals resample whole Bemis–Murcko scaffold groups with replacement 5,000 times and use the 2.5th and 97.5th percentiles. Acyclic molecules share one group. These intervals quantify uncertainty in the **mean difference**.

The separate **90% prediction intervals** covered 538 of 605 measurements in each version. Mean width narrowed from 3.153 to 2.944 logS. The development-set 40th percentile of predicted error scale identified 186 lower-uncertainty test molecules (30.7%). Their MAE was 0.509. This selective result applies only to that subset. See the [paired metrics and ablations](../results/comparison.json).

## Worked example

EPA S2 row 1162, counting the header, has a scaffold absent from fitting. To compare versions after downloading the model, run both commands.

```bash
python -m molsol.cli --original --smiles "CCCCCCC1CCCC(=O)O1"
python -m molsol.cli --smiles "CCCCCCC1CCCC(=O)O1"
```

| Result | logS | mmol/L |
|---|---:|---:|
| Experimental | −2.45390 | 3.516 |
| Precision 1.0 | −3.04769 | 0.896 |
| Precision 1.1 | −3.00358 | 0.992 |

Multiply 10 raised to the logS value by 1,000 to obtain mmol/L. The 1.1 interval spans 0.087–11.24 mmol/L and includes the measurement. Even with a nearest-neighbor Tanimoto similarity of 0.806, the point estimate underestimates the concentration by a factor of 3.55.

## Retention and limits

The [earlier panels](../results/retention.json) check whether previous performance was retained. They were already scored during development of 1.0.

| Earlier panel | Molecules | MAE 1.0 → 1.1 | 1.1 coverage |
|---|---:|---:|---:|
| Internal scaffold holdout | 483 | 0.599 → 0.597 | 92.3% |
| OChem | 968 | 0.847 → 0.835 | 83.9% |
| BigSolDB 2.1, water | 373 | 0.912 → 0.892 | 82.6% |
| SolCbio3, intrinsic solubility | 874 | 0.754 → 0.732 | 88.3% |

Internal holdout RMSE increased from 0.833 to 0.839. The external panels overlap each other and SolCbio3 measures a different endpoint. Keep the panels separate.

The [EPA compilation](https://doi.org/10.1021/acs.chemrestox.2c00379) shares some providers with earlier collections. Over 75% of measurements lacked temperature metadata and pH was rarely reported. Connectivity filtering cannot establish independent laboratory provenance or exclude prior exposure during upstream pretraining. Verify predictions experimentally when pH, crystal form or precise concentration matters.
