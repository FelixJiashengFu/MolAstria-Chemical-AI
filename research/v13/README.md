# MolAstria 1.3 training and audit

1.3 uses the frozen CheMeleon graph encoder, historical 1.2 feature matrices and a newly trained multi-task ensemble. Its 15 readout networks contain 10,562,115 trainable parameters. Each trial uses a fresh optimizer. Five cross-task kernels are solved separately and combined by averaging dual coefficients. Two CatBoost models were trained to the initial search ceiling and then continued from checked prefixes. A third, much smaller tree model is only used by the optional physical-input model. 1.2 precision is an unchanged control.

## Isolation

Five outputs are shown to users. Internally, the five learning tasks are conventional water, literature aqueous, near-neutral assays, intrinsic S₀ and kinetic measurements. The automatic view interpolates the first three only. Source identifiers and all held-out measurements are excluded from graph input. The 1.3 branch removes contacts between held-out and fitting structures using both connectivity and stereochemistry-free canonical tautomers. Old 1.2 scores are preserved. Scaffolds may occur in more than one lane when already known to the parent. Structural overlap with unsupervised pretraining has not been audited.

- The [initial protocol](protocol.md) was recorded before fitting. Conventional and annotated water values use different internal heads. Data related by an upper or lower limit contribute to a one-sided loss for selected networks and never appear as exact references.
- [Support-aware S₀](support.md) is a follow-up motivated by an observed ChEMBL shortfall. A domain discriminator and a robust regression on paired differences estimate an alternative to the original S₀ readout. Its evaluation is retrospective on the first set of panels. Forecasts for 43 additional QDB.257 structures were locked before reading their outcome table.
- [Physical inputs](physical.md) form a separate, retrospective study. The fitted residual of the General Solubility Equation uses independently supplied melting point and neutral logP. It does not replace the SMILES-only result.
- [Local calibration](local_sim.py) simulates a user holding a separate set of same-assay measurements. Results need those extra labels and are not directly comparable to zero-shot evaluation.

## Reproduction layout

The public code does not contain raw workbooks, source assay archives, cached features or per-molecule holdout labels. The scripts document the complete experiment. Exact replay requires the separately retained historical input archive and cached features. These are not release attachments. The original offline experiment used the following directory layout.

```text
new-empty-directory/
  MolAstria-1.2/   archived reference indices, features, raw records and labels
  MolAstria-1.3/   current code and 43 prior model files, no .models/v13/
  lab13/           this directory plus raw inputs, with cache/QDB257.zip
```

Run `python -B -u lab13/replay.py` from the new parent directory. The script refuses a directory containing a fitted 1.3 model or a frozen split. It runs each stage in its own process. Use Python 3.12 with the full Windows environment from the main archive and an NVIDIA CUDA device. The development run used an RTX 2080. A CPU-only full retraining has not been validated. GPU reductions, library revisions and CatBoost metadata can preclude byte-exact reproduction. Recomputed fits must be assessed as separate runs.

The reference data slots in `lab13/raw` are `SolCbio3Database_v1.csv`, `lovric.csv` and `biogen.csv`. Primary sources and conditions are given in the application ATTRIBUTION.md. The QsarDB archive is opened with Python's ZipFile reader. Neither its scripts nor its published model predictions are executed. The phases and required inputs are explicit in replay.py. The report renderer uses only aggregated data. The optional browser test requires Playwright and a local Chrome installation.

## 本地复现

公开仓库提供流程和代码，精确复现还需要单独保存的历史输入档案及特征。拥有完整档案时，请在空目录保留下列三个并列目录。使用完整 Python 3.12 训练环境执行 `python -B -u lab13/replay.py`。原始数据、完整权重与评分标签无需联网读取。复现脚本会拒绝覆盖已冻结的模型或分区。常规使用无需运行训练。初始评估和后续本征校正都有单独的锁定记录。不可把全部数据用于拟合后再把原来的测试分数当作独立验证。
