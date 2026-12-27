# Releases · 发行记录

## 1.4.0 · 2026-12-27 UTC

- Added 35,355 distinct training connectivities from PubChem AID 1996 and calibrated three nested screening probabilities. The 10 mg/L AUROC was 0.925 on held-out scaffolds and 0.886 on NCATS.
- Added one- and two-reference curves from 10–60 °C, a literature option and a revised automatic mixture. The conventional water and paired intrinsic estimates retain the 1.3 readouts.
- Preserved 1.3 comparisons in the source and Windows builds. Added the 1.4 model manifest, portable CPU checks and a [local interactive audit](results/report-1.4.html).
- Calibration varies across protocols. The automatic forecast on 1,718 historical literature records had MAE 0.696 versus 0.694 for the parent. Direct literature mode remains experimental.

1.4.0 的程序见 [GitHub](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.4.0)，权重见 [Hugging Face](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.4.0)。新增 pH 7.4 筛选与温度趋势，保留 1.3 对照。使用方法见[中文指南](README.zh-CN.md)。

## 1.3.0 · 2026-12-26

- Trained 15 graph readouts, five cross-task kernels and two continued tree ensembles on 20,013 distinct training connectivities. Five selectable views include intrinsic, kinetic and near-neutral measurements.
- Added same-endpoint neighbors, an explicit paired correction for S₀, optional melting point and neutral logP input, ideal pH scenarios, concentration screening and local calibration from a separate assay table.
- On 2,105 new Biogen measurements, MAE changed from 0.711 to 0.557 logS. Water and intrinsic panels remain mixed. See [full validation](results/report-1.3.html) for retrospective versus newly held-out results.
- The desktop and CLI default to graph inference. The Python constructor retains its legacy default. Select `continuation="1.3"` for the new graph model. The original 43 model files remain intact in the full package.

1.3.0 新增 Windows x64 免安装版和多终点分子图模型，1.2 仍可单独下载。1.3 的推理包、训练方法及验证结果见[使用说明](README.zh-CN.md)。

## 1.2.0 · 2026-12-26

- Continue the 1.1 fusion networks, tree ensembles, joint kernel and labeled TabICL context to 15,724 fitting structures. The public [model release](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.2.0) preserves the original 34 assets and adds nine under `v12/`.
- Add a separately calibrated three-branch compact mode and retain 1.1, 1.0 and the 2D fast path. Bound CPU memory use in TabICL while preserving the complete reference context. Explicit MPS keeps TabICL on CPU.
- Provide bilingual [methods](docs/CONTINUATION-1.2.md), a [parameter atlas](docs/parameters/README.md), the [training recipe](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/tree/main/research) and [eight-panel comparisons](results/metrics.csv).
- The 1,718-molecule temporal panel improved by 21.6% in MAE. There was no clear EPA S2 improvement. Intrinsic-solubility error increased. Read the [limits](docs/CONTINUATION-1.2.md) before using the model on very insoluble compounds.

从 1.1 原检查点续训，保留旧版对照和 Apple Silicon 路由。新增轻量模式、CPU 分块处理、两组区间校准和中英双语技术说明。新增时间留出集的 MAE 下降 21.6%。旧 EPA S2 未确认改善，本征溶解度误差上升，极难溶分子存在高估风险。

## 1.1

The [parent weights](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.1) remain available. The [previous source](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/tree/45cfeec7303743886e94e1557b7dd765d96987c3) includes the original Apple Silicon adaptation.
