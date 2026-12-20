# MolAstria Chemical AI · 水溶解度预测

**[English](README.md)** · [模型权重](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI) · [源代码](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI) · [验证指标](results/comparison.json) · [来源与许可](ATTRIBUTION.md)

输入一条 SMILES，估算有机小分子在近室温水中的溶解度。结果包括 **logS、mol/L、mg/L、目标 90% 预测区间**，并列出相似训练分子的实测值和适用范围提示。支持中文桌面界面、Python 和命令行批量计算。

![香豆素的精细模式预测为 −1.841 logS，约合 14.4 mmol/L。目标 90% 区间为 −3.294 至 −0.388 logS。](coumarin-zh.png)

以香豆素为例，训练集包含相同骨架，但没有相同的分子连接结构。预测点值约为 14.4 mmol/L，区间却横跨近三个数量级。适合初筛排序，需要精确浓度时应做实验确认。

## 快速开始

建议使用独立的 **Python 3.12** 环境。模型文件约 531 MiB，PyTorch 等依赖还需要额外空间。下载脚本只从固定的 Hugging Face 提交获取运行资产，保存到 `.models/`，并逐个核对 SHA-256。以后可用 `python download_model.py --check` 离线检查完整性。

```bash
git clone https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python smoke_test.py
python -m molsol.cli --smiles "O=c1ccc2ccccc2o1"
```

测试脚本会比对香豆素在两种模式下的预测，并检查程序能否拒绝盐。已验证的环境为 Windows x64、PyTorch 2.13.0、CUDA 12.6、RDKit 2026.09.1 和 RTX 2080。相同平台可将上述 `requirements.txt` 替换为 `requirements-win.txt` 以匹配已验证的依赖。程序会检查 RDKit 版本。其他平台尚未实测。

## 选择计算模式

| 模式 | 推荐用途 | 香豆素 logS |
|---|---|---:|
| `precision` · 1.1 精细 | 对重点分子计算三维构象并使用续训权重 | −1.841 |
| `fast` · 1.0 快速 | 用二维结构批量初筛，支持 CPU | −2.001 |
| `--original` · 1.0 精细 | 与续训前的相同模型比较 | −1.903 |

### 中文桌面程序

在有图形界面的环境中运行以下命令。若已通过 Windows 锁定清单安装依赖，可直接执行第二行。

```bash
python -m pip install PySide6-Essentials==6.12.1
python -m molsol.desktop
```

### Python 调用

```python
from molsol.predict import Predictor

model = Predictor(device="auto")
result = model.predict("O=c1ccc2ccccc2o1", mode="precision")
if "error" in result:
    raise ValueError(result["message"])
print(result["logS"], result["lower90"], result["upper90"])
print(result["mg_L"], result["max_tanimoto"], result["warnings"])
```

批量调用可复用 `model.predict_many(smiles, mode="fast")`。设置 `device="cpu"` 可指定 CPU，初始化时设置 `continuation=False` 可加载续训前的精细权重。

### 批量导出和原版对照

```bash
python -m molsol.cli --mode fast --device cpu --csv examples.csv --out estimates.csv
python -m molsol.cli --original --smiles "O=c1ccc2ccccc2o1"
```

输入使用 UTF-8 编码，需含 `SMILES` 列，可选 `id` 列。导出会保留行号或输入 ID，单列错误原因，不覆盖同名文件。返回码 2 表示有部分记录未通过检查。

## 解读结果

`logS` 表示 log₁₀[S / (mol·L⁻¹)]，误差 1 对应浓度相差 10 倍。`lower90` 和 `upper90` 使用相同尺度。`mol_L` 与 `mg_L` 是点估计的浓度换算。`in_training` 判断连通性是否见过，`max_tanimoto` 表示 Morgan 指纹相似度。不同分子的指纹也可能完全相同。

两版精细模式在同一批 605 个 EPA S2 留出结构上比较。这些分子均未参与训练、模型选择或区间校准。

| 评价指标 | 1.0 | 1.1 |
|---|---:|---:|
| 平均绝对误差 MAE ↓ | 0.819 | **0.765** |
| 均方根误差 RMSE ↓ | 1.170 | **1.119** |
| 决定系数 R² ↑ | 0.701 | **0.727** |
| 250 个训练未见骨架分子的 MAE ↓ | 0.923 | **0.875** |
| 浓度误差在 10 倍以内 | 430/605 | 452/605 |
| 目标 90% 区间的实际覆盖率 | 88.9% | 88.9% |
| 浓度误差超过 100 倍 | 46 | 47 |

总体 MAE 降低 **6.6%**。按 288 个骨架组做配对重采样，MAE 差值为 −0.054 logS，95% 区间为 [−0.076, −0.024]。未见骨架子集覆盖率为 87.6%。训练数据与模型同时更新，不能把改善全部归因于架构变化。[配对指标](results/comparison.json) · [旧面板复测](results/retention.json)

## 适用范围

- 支持单组分、含碳、净电荷为零、3–70 个重原子的结构。元素限 H、B、C、N、O、F、Si、P、S、Cl、Br、I。不支持盐、混合物、同位素标记和自由基。
- 模型不能指定精确 pH、温度、晶型或离子平衡，精细模式还需要获得收敛的三维构象。EPA 数据中大量记录缺少温度信息，原始实验来源也可能与其他汇编重合。
- 区间覆盖率反映一组分子的表现，不能保证单个分子的预测正确。对相似度低、可能电离或区间过宽的分子，应优先实测。

## 模型与数据

精细模式结合 CatBoost、Monroe 三维核回归、融合 CheMeleon 与 Monroe 表征的本地神经网络，以及 TabICLv2 上下文回归。1.1 从原模型权重续训，增加门控残差，增量更新树模型、核回归和参考上下文，保留四个外层组合系数。

模型快照含 4,923 个 AqSolDBc 拟合结构和 1,173 个 EPA S1 新增结构的参考表、标签及推理矩阵。另有 260 个结构用于开发，219 个用于区间校准。发布内容用于本地推理，不包含原始实验工作簿或完整训练环境。请查阅[数据来源、处理过程和许可说明](ATTRIBUTION.md)。
