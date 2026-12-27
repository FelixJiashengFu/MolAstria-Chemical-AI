# Parameter atlas · 参数文件导航

[English guide](../../README.md) · [中文指南](../../README.zh-CN.md) · [72 parent files](../../model-files.json) · [19 additional files](../../model-files-1.4.json) · [Pinned snapshot](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.4.0)

All paths below are relative to the local `.models/` directory. Indices start at zero. Each checksum identifies the binary containing the exact weight values. The tables record layout and model metadata without duplicating the arrays of measured labels.

下表均使用本地 `.models/` 内的相对路径，列号、位号和树编号从 0 开始。各权重的实际数值保存在清单对应的二进制文件内。此处公开布局及模型元数据，便于定位任意一层和核对参数量。


## 1.4 · Screen and temperature extension

The [12 screening networks](../../results/v14/inventory.json) add 8,194,140 neural parameters used in the screening output. Alongside the frozen encoder the screening path uses 16,908,380 weights and biases. These counts exclude running statistics and dormant legacy targets. The 1,285-tree probability adjustment and 1,249-tree routing classifier, thermal fit and bridge coefficients are separate. [arrays.csv](arrays.csv) records the NumPy layouts of the new readouts and tree arrays.

1.4 完整推理清单由 72 个原有文件和 19 个新增文件组成。只使用图模型时需 49 个文件。筛选网络与常规 1.3 预测共享编码器，参数量不能简单相加。详见[方法](../METHODS-1.4.zh-CN.md)。

## Graph 1.3 · 多终点分子图

The [architecture](../../results/v13/architecture.json) and [15 readouts](../../results/v13/networks.csv) account for 10,562,115 trainable head parameters. Including the frozen graph encoder, the deployed graph model loads 19,276,355 neural parameters. Separate tree models contain 7,048 and 7,019 trees, with 923 additional trees used only by the optional physical-input model. The kernel has an 18,241 × 5 matrix of dual coefficients.

1.3 新增 29 个推理文件。完整版本保留了前代 43 个文件。详见[训练与分区审计](../METHODS-1.3.zh-CN.md)、[模型清单](inventory.json)、[张量](tensors.csv)、[数组](arrays.csv)和[决策树](trees.csv)。参数数量区分冻结的编码器、读出网络、树和核系数。

## 1.2 point estimates and controls · 点预测与对照

The [1.2 manifest](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/blob/v1.2.0/model-files.json) adds nine assets to the 34 parent files. Paths are relative to the repository root for a full Hub snapshot. The table below counts each named parameter once, including shared modules.

| Route | Parameters for the estimate | Unique parameters executed including the parent comparison |
|---|---:|---:|
| 1.2 precision | 97,766,990 | 99,633,392 |
| 1.2 compact | 69,221,999 | 71,088,401 |
| 1.1 precision | 97,766,990 | 97,766,990 |
| 1.0 precision | 97,601,100 | 97,601,100 |
| 1.0 fast | 19,616,455 | 19,616,455 |

The two 1.2 networks contribute 1,866,402 updated parameters. Frozen encoders, TabICL, learned tensors, buffers, training references and kernel coefficients have distinct roles. The [inventory](inventory.json) separates these categories. Fast mode uses the original graph-only route. The 1.2 implementation also runs the original 1.1 components for comparison, even when all transfer weights are one.

1.2 两套融合网络实际更新 1,866,402 个参数，预训练编码器与 TabICL 权重冻结。表中分别给出点预测用到的参数量、计入 1.1 对照时的去重执行参数量。轻量模式不运行 TabICL。下表列出本次增加的九个文件。

| Files | What changed · 变化 |
|---|---|
| `v12/long/gated_{97,347}.pt` | Two continued networks selected at epoch 36 of 62 · 两套续训权重 |
| `v12/hybrid_{7,71}.cbm` | 5,140 and 4,910 trees with intact 1.1 prefixes · 保留旧树前缀 |
| `v12/structure.cbm` | 220 trees to assign interval calibration groups · 仅用于区间分组 |
| `v12/kernel_joint.npz` | 15,724 dual coefficients and per-row regularization · 核系数与正则化 |
| `v12/extension.npz` | Descriptor, fingerprint, 3D and context arrays for 9,628 molecules · 新增实验参考数组 |
| `v12/records.csv` | 9,628 labeled ChEMBL 37 references with activity IDs · 带编号的实验表 |
| `v12/model.json` | Model selection, risk cutoffs, calibration and hashes · 配置与校验值 |

[1.2 forward trace](coumarin-1.2.json) · [62 epochs](../../results/nn_long.json) · [Parameter changes](../../results/network_change.csv) · [Evaluation](../CONTINUATION-1.2.md) · [中文方法](../CONTINUATION-1.2.zh-CN.md)

## Parent models · 1.0 与 1.1


| Assets | Precision 1.1 | Precision 1.0 | Fast 1.0 | Purpose · 用途 |
|---|:---:|:---:|:---:|---|
| `pretrained/chemeleon_mp.pt` | ✓ | ✓ | ✓ | Frozen 2D graph network · 冻结二维图网络 |
| `vendor/monroe_src/checkpoints/default/{config.json,weights.pt}` | ✓ | ✓ | | GRIT encoder only · 只用编码器 |
| `pretrained/tabicl-regressor-v2-20260212.ckpt` | ✓ | ✓ | | One frozen regressor · 单份冻结参数 |
| `artifacts/model.json` | ✓ | ✓ | ✓ | Base weights, feature names and scales · 基础组合系数、特征和尺度 |
| `artifacts/{references.npz,training_index.csv}` | ✓ | ✓ | ✓ | Original feature bank and 4,923 reference rows · 原参考库 |
| `artifacts/hybrid_bits.json` | ✓ | ✓ | ✓ | Bit selection in model input order · 固定入模位序 |
| `artifacts/hybrid_{7,71}.cbm` | | ✓ | ✓ | Parent tree pair · 原版树模型 |
| `tuned/hybrid_{7,71}.cbm` | ✓ | | | Continued tree pair, including old trees · 包含旧树的增量模型 |
| `artifacts/spatial.npz` | ✓ | ✓ | | Parent 3D kernel data · 旧版参考嵌入及核参数 |
| `tuned/spatial_append.npz` | ✓ | | | Extra rows and **all** 6,096 updated coefficients · 新增特征及整组新系数 |
| `artifacts/fusion_{97,347}.pt` | Init | ✓ | | Parent state is loaded during 1.1 construction, then replaced by the continued state · 1.1 构造时读取，随后被续训状态覆盖 |
| `tuned/gated_{97,347}.pt` | ✓ | | | Both updated trunks and adapters · 两套续训主干与门控 |
| `artifacts/tab3d.npz` | ✓ | ✓ | | PCA axes, descriptor indices and labeled context · 投影矩阵和原上下文 |
| `tuned/{context_extension.npz,additions.csv}` | ✓ | | | Additional 1,173 context rows and references · 续训参考库 |
| `tuned/delta.json` | ✓ | | | Parent hash, selection, risk cutoffs and calibrated multiplier · 续训配置 |
| `artifacts/scale_precision.cbm` | ✓ | ✓ | | Local error-scale model · 精细模式误差尺度 |
| `artifacts/{trend.json,trend_7.cbm,trend_71.cbm}` | | | ✓ | OLS trend and tree residuals · 线性趋势及残差树 |
| `artifacts/kernel.npz` | | | ✓ | 2D kernel coefficients · 二维核系数 |
| `artifacts/head_{19,37,89,173}.pt` | | | ✓ | Four 443,195-parameter readouts · 四个冻结表征读出头 |
| `artifacts/residual_29.pt` | | | ✓ | Separately adapted graph model · 另一套微调图网络 |
| `artifacts/scale_fast.cbm` | | | ✓ | Fast-mode error scale · 快速模式误差尺度 |
| `results/example.json` | Demo | | | Saved coumarin preview and smoke-test reference · 示例与验收基准 |

The columns describe the forward computation. The default predictor can preload continuation metadata during initialization even when the next call chooses fast mode. The downloader intentionally retrieves the complete set. The settings in `artifacts/model.json` describe the parent. Read `tuned/delta.json` for the 1.1 override.

各列描述实际预测路径。默认初始化可能会提前读取续训元数据，即使随后调用快速模式。下载器统一获取完整资产。原版配置中的版本字段仍为 1.0，1.1 精细模式覆盖项在 `tuned/delta.json` 中。

## Interpreting the tables · 如何读取清单

- [inventory.json](inventory.json) groups named neural parameters, persistent buffers and unused upstream state separately. Monroe stores 74,979,560 scalar entries. Only 58,641,357 are encoder parameters. The other 43,527 encoder entries are buffers and 16,294,676 entries are outside the encoder. TabICL uses the same weights for 16 views in 1.1 and eight views in 1.2. Neither buffers nor inference replicas increase the parameter count.
- [tensors.csv](tensors.csv) gives the source file, literal checkpoint key, role, shape, dtype and scalar count for each tensor. A gated checkpoint contains 933,201 parameters plus 5,783 buffers (mean and scale vectors of length 2,889 and five trend coefficients).
- [arrays.csv](arrays.csv) describes all 48 NumPy entries. The `bytes` field is uncompressed array storage. The coefficients column shows small trends, regularizers and ordered column choices. The spatial update keeps the parent `reg=0.15` field. The additional block used 0.23 in its solve.
- [features.csv](features.csv) maps the 121 descriptors to each input. A blank means the feature is absent from that particular subset. The trend reserves column 0 for its intercept. The SMARTS labels are feature names. For instance, `zwitterion` counts a positive-charge pattern and does not establish the molecule's protonation state.
- [morgan.csv](morgan.csv) links each appended tree column to its original Morgan bit. [trees.csv](trees.csv) lists realized depth and leaf slots for all eleven stored CatBoost files. The 1.1 prediction models include the original tree prefixes. Never sum those files to estimate the cost of a single query.
- [continuation.csv](continuation.csv) contains aggregate measurements logged during the two continuation experiments. It cannot be recovered from the final weights alone. [coumarin.json](coumarin.json) is the original 1.1 inference trace. The kernel row sums can be large and cancel each other, so those partial sums should not be interpreted as chemical effects.

张量表按参数、缓冲区、上游未使用状态分类。每份门控网络存有 933,201 个参数和 5,783 个缓冲区元素。树表列出全部十一个 CatBoost 文件的实际深度与叶值位置。续训树包含原树前缀，重复计数会高估一次推理的规模。数组表中的字节数按解压后的数组计算。趋势项第 0 列是截距。特征表空白表示该子集没有选中此特征。SMARTS 字段是模式计数，例如 `zwitterion` 只匹配特定正电荷，不能据此判断真实质子化状态。训练曲线来自实际运行日志，无法单靠最终权重重建。香豆素核展开的分组项可能较大且正负抵消，不能直接当作化学解释。

## Verify and inspect · 核验及读取

From the repository root, use the pinned runtime and a fresh output directory. Run the download step before starting a process that imports the offline predictor. Output files can include labeled context or upstream metadata. Inspect them locally before sharing.

在仓库根目录运行。先下载文件，再导入离线预测器。导出目录须位于仓库外且尚不存在。导出物可能含实验标签或上游元数据，分享前需要检查。

```bash
python download_model.py --check
python tools/inspect_release.py
python tools/trace_prediction.py
python tools/inspect_release.py --export v12/long/gated_97.pt ../gated-97-values
python tools/inspect_release.py --export tuned/spatial_append.npz ../spatial-values
python tools/inspect_release.py --export tuned/hybrid_7.cbm ../hybrid-7-values
```

```python
import json
from pathlib import Path
import numpy as np

with np.load("../gated-97-values/weights.npz", allow_pickle=False) as net:
    print(net["ctrl.weight"].shape)        # (80, 160)
    print(net["res.4.weight"][0, :5])     # first five readout weights

with np.load("../spatial-values/arrays.npz", allow_pickle=False) as kernel:
    print(kernel["alpha"].shape)           # (6096,)
    print(kernel["beta"])                  # intercept and four raw-feature slopes

trees = json.loads(Path("../hybrid-7-values/trees.json").read_text("utf-8"))
print(len(trees["oblivious_trees"]))        # 1190
print(trees["oblivious_trees"][0]["splits"][0])
```

[Inspection code](../../tools/inspect_release.py) · [Forward trace](../../tools/trace_prediction.py) · [Diagram generator](../../tools/draw_architecture.py)

The inspector uses SHA-256-verified local files and PyTorch's weights-only loader. `--write` rebuilds six tables from the assets. The trace and training log are separate. Diagram regeneration requires Matplotlib and Chinese fonts. On Windows the renderer uses Segoe UI and Microsoft YaHei. Different fonts or dependency versions can change rendering or serialized metadata.
