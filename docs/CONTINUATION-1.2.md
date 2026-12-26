# MolAstria 1.2 · Methods and validation

[Overview](../README.md) · [简体中文](CONTINUATION-1.2.zh-CN.md) · [Model and data credits](../ATTRIBUTION.md) · [Machine-readable results](../results/paired.json)

## Measurements and splits

The original precision model was trained on 4,923 AqSolDBc structures and a further 1,173 EPA S1 structures. The 1.2 update screened 62,193 ChEMBL 37 Solubility records. The fit expansion contains 9,851 measurements for 9,628 structures. Converted nanomolar values use log₁₀(value) − 9. For µg/mL, the conversion is log₁₀(value) − 3 − log₁₀(molar mass in g/mol). Measurements were grouped within a selected condition. Ambiguous connectivity groups were excluded.

Only explicitly quantified physical measurements with identified units were eligible for the expansion. The protocol excludes explicit kinetic or intrinsic endpoints, mixtures, flagged records and incompatible conditions. Metadata cannot establish that every measurement reached equilibrium. Among the added structures 7,696 had a buffer description or a specified pH. The remaining 1,932 had an aqueous description without those qualifiers.

New entries were checked against previous splits by connectivity and a stereochemistry-stripped, canonical tautomer representation. Test scaffolds unseen in 1.1 were kept out of the update. Common scaffolds already in the earlier fit could recur across partitions. Dates indicate ChEMBL publication years. No claim is made about a compound's first synthesis date or upstream pretraining exposure.

| Partition | Planned | Valid 3D | Role |
|---|---:|---:|---|
| Additional training | 9,646 | 9,628 | Supervision and reference bank |
| Development | 1,428 | 1,428 | Selection, alongside 260 prior EPA development cases |
| Calibration | 1,430 | 1,429 | Intervals, alongside 219 prior EPA calibration cases |
| Publications from 2023 onward | 1,720 | 1,718 | Primary new holdout |
| AstraZeneca CHEMBL3301364 | 1,582 | 1,582 | Independent held-out assay, pH 7.4 |
| Additional pure water | 53 | 53 | BigSolDB 2.2 and MixtureSolDB v3 water endpoints |

For the AstraZeneca comparison, relation symbols were absent. Only measurements inside the reported range were used. Pure-water measurements were taken within 5 K of 298.15 K, choosing the closest temperature and taking a median by DOI, then molecule. Where molarity was unavailable the conversion approximates solution volume by solvent volume.

## Continuation

Both 933,201-parameter gated networks were loaded strictly. Initial predictions matched before any optimizer step. The input normalization buffers and trend were retained. AdamW was restarted with weight decay 0.015. The selected long run used peak trunk learning rate 0.00018 and 3.5 times that rate for the gate and correction. The loss combined per-member robust errors, older-label replay and a teacher penalty. The selected checkpoint was epoch 36 of 62. Other candidates also tested pairwise supervision. The deployed run omitted that auxiliary loss. Fifteen historical measurements above 1,500 g/L by unit conversion received a lower replay weight without changing their stored labels.

Each tree ensemble gained 950 trees, followed by 3,000 more after development loss continued to decline. Prefix predictions on all 6,096 old fitting examples were unchanged. Joint kernel regression retained the trend and transformations and solved for a correction from the previous dual padded with zeros. High-magnitude legacy coefficients and extreme-concentration flags received stronger regularization. The context projection still has 85 columns. The number of TabICL views changed from 16 to eight together with the context expansion.

Selection compared 576 combinations, including equivalent settings. It used MAE + 0.2 RMSE, with 52% weight on the EPA development panel, 48% on the new development panel, and a penalty for historical deterioration. The winning point predictor takes the complete continued outputs. It does not switch predictions according to the structural classifier. The older networks are executed separately to report a 1.1 comparison.

## Interval construction and validation

The balanced source classifier is used to separate calibration populations. The raw margin splits 1,648 calibration cases at zero. For each group, the multiplier is the larger of a finite-sample molecule quantile and a scaffold-balanced quantile of the absolute residual divided by its predicted error scale. For precision these multipliers are 2.67442 for the legacy-like group (253 molecules) and 1.94059 for the transfer-like group (1,395). Compact has independent multipliers. The 90% target is empirical and may fail after a distribution shift.

![Predicted and experimental logS values on the 1,718-molecule holdout. Both panels use the same axes, with 1.1 on the left and 1.2 on the right.](figures/1.2-recent.svg)

The observed spread of 1.2 predictions was 0.657 logS on the primary panel, compared with 0.956 for measured values. Of the 80 observations with measured logS ≤ −6, all were overestimated. MAE on those 80 increased from 1.286 to 1.774. This analysis was performed after inspecting the test outcomes. The measured threshold is unavailable at inference. On the 393 records whose descriptions mentioned equilibrium, thermodynamic conditions, a shake flask or a solid starting material, MAE changed from 0.815 to 0.672. Those descriptions alone do not establish experimental quality.

All 605 historical EPA S2 observations are retained, including seven candidate tautomer matches and three flagged concentrations. Excluding both types of flags only for sensitivity analysis left 595 observations and MAE changed from 0.7455 to 0.7493. The full historical MAE difference was +0.0047, with a scaffold interval spanning zero. Previously reported panels measure retention. Do not pool their sample counts.

[Training log](../results/nn_long.json) · [Development selection](../results/selection.json) · [Ablations](../results/ablation.json) · [Secondary checks](../results/diagnostics.json) · [Error tails](../results/tails.csv) · [Paired uncertainty](../results/paired.json) · [CPU check](../results/bounded_cpu.json)

## Reproduction boundary

The public inference files include experimental references used as model context. Training and test source tables are excluded. The [research directory](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/tree/main/research) lists the private historical inputs required for an exact rerun. [Evaluation hashes](../results/evaluation.json) identify the original feature-based assessment. Client-only CPU batching and integration of the Apple runtime followed scoring. The trained weights and interval multipliers are unchanged.
