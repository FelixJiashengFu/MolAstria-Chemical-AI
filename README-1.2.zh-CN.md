# MolAstria Chemical AI · 1.2

[English](README-1.2.md) · [GitHub 发行版](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.2.0) · [模型权重](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.2.0) · [参数清单](docs/parameters/README.md) · [Apple Silicon](docs/APPLE.zh-CN.md) · [数据与许可](ATTRIBUTION.md)

输入一个小分子的 SMILES，在本地估计近室温下的**水相溶解度**。结果包括 log₁₀(S / (mol·L⁻¹))、mol/L、mg/L、目标 90% 的预测区间，以及结构相近分子的实验值。Python 和 JSON 返回三个近邻，CSV 导出最近的一个。

**1.2 从 1.1 的原检查点继续训练**，新增 9,628 个 ChEMBL 37 分子。在 2023 年及以后文献的 1,718 个留出分子上，平均绝对误差从 0.874 降至 **0.685 logS**。不同测量终点的结果有差异。SolCbio3 本征溶解度面板上的误差从 0.732 升至 0.805，用户可切回 1.1 对照。

![八个面板的 MAE 差值与按骨架配对重采样的 95% 区间。三个新增面板的误差下降，本征溶解度面板误差上升，其余四个面板变化方向不明确。](docs/figures/validation-1.2-zh.png)

## 本地运行

在 Python 3.12 环境中使用与本机匹配的 PyTorch 构建。若从源码安装，执行以下命令。

```bash
git clone --branch v1.2.0 https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python verify.py
python smoke_test.py
python -m molsol.cli --mode compact --smiles "O=c1ccc2ccccc2o1"
```

GitHub 发行版的应用 ZIP 已包含权重。完整解压到新文件夹，安装依赖后可跳过下载步骤。使用 `python download_model.py --check` 可以离线检查现有安装。

43 个推理文件合计约 595 MiB。SHA-256 清单覆盖模型权重、带实验标签的参考表和校准配置。GitHub 源码默认使用 `.models/`，完整 Hugging Face 快照默认从仓库根目录读取模型。可以通过 `MOLASTRIA_MODEL_DIR` 指定其他目录。公开模型可匿名下载。

```python
from molsol.predict import Predictor

model = Predictor(device="auto", continuation="1.2")
row = model.predict("O=c1ccc2ccccc2o1", mode="compact")
if "error" in row:
    raise ValueError(row["message"])
print(row["logS"], row["lower90"], row["upper90"])
print(row["neighbors"][0], row["warnings"])
```

| 模式 | 计算内容 | 香豆素 logS |
|---|---|---:|
| `--mode compact` | 1.2 轻量模式，使用续训后的树、空间核和融合网络，独立校准区间 | −1.620 |
| `--mode precision` | 1.2 精细模式，使用四个分支，并计算 1.1 的预测值作对照 | −1.795 |
| `--version 1.1` | 1.1 精细模式 | −1.841 |
| `--version 1.0` 或 `--original` | 1.0 原版精细模式 | 见原版记录 |
| `--mode fast` | 1.0 二维快速模型，无需构象 | −2.001 |

只有 CPU 时建议先用**轻量模式**。完整精细模式为默认选项，会运行两套参考上下文。CPU 版分块执行列编码、行交互和查询注意力，同时保留全部训练键和值。11 个输入的完整复测用时约 11.6 分钟，预测和区间与 GPU 结果最大相差不到 0.00001 logS。RTX 2080 热启动后批量预测 6 个轻量模式示例用时约 0.47 秒。硬件、结构和初次加载都会影响速度。

```bash
python -m molsol.cli --mode compact --csv examples.csv --out estimates.csv
python -m molsol.cli --version 1.1 --smiles "O=c1ccc2ccccc2o1"
python smoke_test.py --full
```

输入表至少包含 `SMILES` 列，也可提供 `id`。输出文件需使用新名称。返回码 2 表示批量结果中存在不支持或无效的结构。`in_training` 表示训练集中存在相同连接键。指纹相同并不能确认分子相同。ChEMBL 近邻的活动记录和测定编号见 `nearest_activity_ids` 和 `nearest_assays`。`parent_logS` 是精细 1.2 同时计算的 1.1 对照值。

### 桌面程序

安装 `PySide6-Essentials==6.12.1` 后运行 `python -m molsol.desktop`。Windows 可使用[固定依赖清单](requirements-win.txt)，在本地创建 `.venv` 后可双击启动脚本。[Apple Silicon 指南](docs/APPLE.zh-CN.md)介绍 macOS 启动包和 Metal 选项。显式选择 MPS 时，两套 TabICL 上下文仍在 CPU 上运行。1.2 的数值验证在 Windows CPU 和 CUDA 上完成，本次没有在 Mac 真机上构建复测。

在解压后的应用包或源码目录中安装 Windows 依赖。若使用源码目录，还需要在该虚拟环境中运行权重下载器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
```

![香豆素预测示例，包含设备选择、版本对照、区间和三个近邻](docs/figures/desktop-1.2.png)

## 架构与参数

同一规范结构生成 121 维 RDKit 描述符、2,048 位 Morgan 指纹、2,048 维 CheMeleon 图向量和 720 维 Monroe 三维向量。精细模式在 logS 空间内加权四个分支。

| 分支 | 1.2 实际计算 | 外层权重 |
|---|---|---:|
| CatBoost | 两组续训树分别有 5,140 和 4,910 棵，输入 121 个描述符和 414 个指纹位，取两组输出均值 | 0.176394 |
| 空间核 | 保留物理趋势，更新 15,724 个对偶系数，结合 Tanimoto、线性项和有理二次项 | 0.253531 |
| 门控融合网络 | 两组网络，每组 8 个共享权重的成员。输入宽度 2,889，隐藏层宽度 256 → 192 → 128 | 0.241408 |
| TabICLv2 | 37 个描述符和两组各 24 个主成分，使用 15,724 个带标签参考分子及 8 次集成推理 | 0.328668 |

开发集选择了完整转移，`transfer_weight` 固定为 1。结构分类器只决定预测区间使用哪组校准系数，其输出不能解释为预测正确的概率。轻量模式把前三项权重按比例归一化，并单独校准区间。1.0 快速模式未改变。

### 参数清单

两个续训融合网络共有 **1,866,402 个可训练参数**。两个预训练图编码器与 TabICLv2 权重保持冻结。精细模式的 1.2 点预测涉及 97,766,990 个神经参数，若计入同步执行的两组 1.1 对照网络，一次调用共使用 99,633,392 个不同的神经参数。树、缓冲区、核系数和上下文数据另计。

[逐层张量](docs/parameters/tensors.csv) · [数组](docs/parameters/arrays.csv) · [树清单](docs/parameters/trees.csv) · [描述符](docs/parameters/features.csv) · [指纹选位](docs/parameters/morgan.csv) · [更新量](results/network_change.csv) · [精确配置](docs/parameters/inventory.json)

### 逐步示例

香豆素四个分支的预测分别为 −2.043、−1.521、−1.415 和 −2.152 logS。按上表权重得到 **−1.795**，约合 16.0 mmol/L。目标区间从 −3.319 到 −0.271 logS，精确浓度仍需实测。查看[逐层追踪](docs/parameters/coumarin-1.2.json)，或运行 `python tools/trace_prediction.py`。

## 训练与评估

9,851 条新增实验记录经筛选和聚合，得到 9,628 个新增拟合分子。与 4,923 个 AqSolDBc 分子和 1,173 个 EPA S1 分子合计 15,724 个连接结构。新增结构与旧分区按连接键、去立体互变异构体规范串去重，并保护原有的未见骨架。

续训严格载入两套 1.1 网络，重建 AdamW 优化器，联合学习旧数据和新增实验。所选训练运行了 62 轮，使用第 36 轮的检查点。外层权重保持不变。260 个 EPA 分子和 1,428 个 ChEMBL 分子用于开发选择。另外 219 个和 1,429 个分子用于区间校准。开发集分数包含选择偏差，正式比较见下表。

| 面板 | 分子数 | 1.1 MAE | 1.2 MAE | 轻量 MAE | 1.2 区间覆盖率 |
|---|---:|---:|---:|---:|---:|
| 近年文献 | 1,718 | 0.8741 | 0.6850 | 0.6921 | 89.6% |
| 阿斯利康 | 1,582 | 0.8200 | 0.6470 | 0.6482 | 90.3% |
| 新增纯水 | 53 | 0.9911 | 0.8829 | 0.9024 | 79.2% |
| EPA S2 | 605 | 0.7650 | 0.7697 | 0.7758 | 87.3% |
| AqSolDBc | 483 | 0.5973 | 0.5976 | 0.5952 | 93.8% |
| OChem | 968 | 0.8355 | 0.8319 | 0.8494 | 85.6% |
| BigSolDB 2.1 | 373 | 0.8924 | 0.8619 | 0.8755 | 83.4% |
| SolCbio3 | 874 | 0.7318 | 0.8049 | 0.8155 | 82.3% |

近年文献面板中有 1,674 个训练未见骨架分子，MAE 从 0.873 降到 0.686。全部 1,718 个分子上，MAE 变化按骨架重采样的 95% 区间为 [−0.231, −0.149]，按文献分组为 [−0.254, −0.126]。误差超过 2 logS 的分子从 116 个降至 56 个。1.2 的 R² 仍只有 0.116。若固定预测新增训练标签中位数，MAE 为 0.760。

**适用边界**　事后按实测值分组，80 个 logS ≤ −6 的极难溶分子均被 1.2 高估，MAE 从 1.286 升至 1.774。纯水补充面板只有 53 个分子，目标 90% 的区间覆盖了 42 个。EPA S2 的整体改善没有得到确认。SolCbio3 的本征溶解度比较中，1.1 误差更低。

近年文献、阿斯利康和新增纯水是此次新增的留出面板。时间划分依据文献年份。上游预训练可能见过部分结构。各面板之间或有重叠，未合并计算总分。15,859 个候选结构中有 21 个三维处理失败，包括近年文献测试集的 2 个分子。两版使用完全相同的合格结构进行评估，按骨架配对重采样 10,000 次。

[方法与评估](docs/CONTINUATION-1.2.zh-CN.md) · [汇总指标](results/metrics.csv) · [配对统计](results/paired.json) · [轻量模式](results/compact.csv) · [区间校准](results/calibration.json) · [训练源码](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/tree/main/research) · [参数复核](results/parameters.json)

## 数据来源与范围

仅接受单个净电荷为零、含碳且有 3–70 个重原子的分子。元素范围为 H、B、C、N、O、F、Si、P、S、Cl、Br、I。不接受盐、混合物、同位素和自由基。轻量与精细模式都需要收敛的三维构象。单条 SMILES 不能指定实验 pH、晶型或温度。新增训练分子中 7,696 个来自缓冲液或注明 pH 的测量，另有 1,932 个提供水相描述但没有上述标注。

推理快照包含 **15,724 个带标签参考分子**。ChEMBL 衍生表采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)，使用前请查阅[来源、修改说明与许可](ATTRIBUTION.md)。不含原始工作簿、逐分子留出表或私人缓存。

**历史技术文档**　[1.1 编码器](docs/ENCODERS.zh-CN.md) · [1.1 训练](docs/TRAINING.zh-CN.md) · [1.1 评估](docs/EVALUATION.zh-CN.md) · [1.1 权重](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.1)
