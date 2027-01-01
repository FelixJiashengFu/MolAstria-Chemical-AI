# MolAstria Chemical AI 1.4.0

[GitHub 发行页](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.4.0) · [Windows 免安装版](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-Windows-x64.zip) · [Python 图模型包](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-Graph.zip) · [Python 完整包](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-Full.zip) · [Hugging Face 权重](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.4.0) · [下载验证报告](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.4.0/MolAstria-Chemical-AI-1.4.0-validation.zh-CN.html)

[English](README.md) · [离线验证报告](results/report-1.4.html) · [方法与局限](docs/METHODS-1.4.zh-CN.md) · [训练复现](research/v14/README.md) · [数据与许可](ATTRIBUTION.md) · [1.3 说明](README-1.3.zh-CN.md)

<a href="https://github.com/FelixJiashengFu/MolAstria-Chemical-AI#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="182" height="36" alt="在 GitHub 点星 · MolAstria-Chemical-AI"></a>

输入一个净电荷为零的有机分子 SMILES，在本地估计水溶解度。1.4 增加了 pH 7.4 筛选、纯水温度曲线和文献水相选项。1.3 可作为对照。下载整包后可直接在本机离线预测。

![中文版桌面与六个常规终点](docs/figures/desktop-1.4.png)

## 如何使用

**Windows x64 免安装版** 完整解压后双击 `Open MolAstria.cmd`。内置 Python 和 NumPy，在 CPU 上计算。双击 `Check.cmd` 检查文件和离线预测。此包没有额外的 Windows 数字签名。独立的动态库、许可和对应源码位置见 [Windows 运行库说明](tools/portable/README.md)。

**Python 图模型包和完整包** 需要 Python 3.12。图模型包使用 `requirements-graph.txt` 中的依赖，完整包也包含旧版 1.0–1.2 所用的权重。1.4 需要随包附带的 `.models/v14`、`.models/v13` 和图编码器。如果仅克隆了源码，请先执行 `python -m pip install huggingface-hub==2.8.0` 和 `python download_model.py`，即可从 [Hugging Face 1.4](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.4.0) 匿名下载并校验所需权重。完整包已含全部 91 个模型文件。桌面需要 PySide6-Essentials 6.12.1。

```powershell
python -m pip install -r requirements-graph.txt
python -m pip install PySide6-Essentials==6.12.1
python verify.py
python smoke_test.py --device cpu
python start_desktop.py
```

### 估计常规 logS

结构需含 3–70 个重原子。支持 H、B、C、N、O、F、Si、P、S、Cl、Br、I。盐、混合物、带净电荷的结构、带同位素标记的结构和自由基会返回原因。模型不会自动去盐。

| `--endpoint` | 含义 |
|---|---|
| `auto` | 综合水相。按结构调整三类数据的权重。权重不能用来确定实际缓冲液或 pH。 |
| `water` | 常规水相，沿用 1.3。原始实验条件并不完全相同。 |
| `literature` | 文献水相。实验选项，使用未标明缓冲条件的水相数据，不能当成纯水结果。 |
| `buffer` | 近中性缓冲液，未锁定某个具体 pH。 |
| `intrinsic` | 未电离形态的本征溶解度 S₀，保留 1.3 的配对校正及其权重。 |
| `kinetic` | 动力学实验估计，受时间、介质和操作方法影响。 |

```powershell
python -m molsol.cli --smiles "CC(=O)Nc1ccc(O)cc1" --endpoint all
python -m molsol.cli --endpoint buffer --csv examples.csv --out buffer.csv --target-mg-l 10
python -m molsol.cli --version 1.3 --endpoint auto --smiles "CC(=O)Nc1ccc(O)cc1"
```

返回 log₁₀[S / (mol·L⁻¹)]、mol/L、mg/L、预测区间和三个同类实验近邻。`--target-mg-l` 判断预测区间与指定浓度的相对位置。`--endpoint all` 每个分子输出六行常规结果。两类专用实验请分别导出。

### 预测 pH 7.4 筛选是否达标

![pH 7.4 筛选示例](docs/figures/screen74-1.4.png)

```powershell
python -m molsol.cli --screen-74 --smiles "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
python -m molsol.cli --endpoint screen74 --csv examples/screen74.csv --out my-screen.csv
```

仅适用于含氮分子。实验参考 [AID 1996](https://pubchem.ncbi.nlm.nih.gov/bioassay/1996)，pH 7.4 PBS、2% DMSO、初始浓度 200 µmol/L。`p_ge_10_mg_L` 表示达到 10 mg/L 的概率。1、10、30 mg/L 三个目标随浓度升高概率不增，超出协议报告范围的值为空。例如 30 mg/L 对咖啡因约为 154.5 µmol/L，超过 150 µmol/L 上界。没有氮的分子仍能使用其他适用的常规终点。

`q` 表示先把实验值限制在 3–140 µmol/L 内，再取以 10 为底的对数。`clipped_uM` 及其预测区间是有上、下限的筛选读数。真实浓度可能落在边界外。请勿把达标概率或 Q 当作无限制的平衡 logS。

### 查看纯水温度趋势

![纯水温度趋势视图](docs/figures/temperature-1.4.png)

```powershell
python -m molsol.cli --smiles "CC(=O)Nc1ccc(O)cc1" --temperature-c 10 25 37 50 60
python -m molsol.cli --smiles "CC(=O)Nc1ccc(O)cc1" --temperature-c 20 25 37 45 55 --reference-c 25 --reference-logs -2.0 --second-c 45 --second-logs -1.58 --out curve.csv
```

第二条命令中的实测值为演示输入，请换成同一分子、同一固体形式和实验条件下的实际 logS。只有一个点时省略第二组参数。目标和参考点均须在 10–60 °C 内，双点至少相距 10 °C。起点验证范围为 20–30 °C。批量模式不给多种分子套用同一实测值。未给实测值时，以常规水相模型作为 25 °C 起点，绝对浓度区间很宽。单点模式使用所有拟合分子的共同斜率。双点模式按绝对温度的倒数连接两个点。

### Python 与本地实测校准

```python
from molsol.predict import Predictor

model = Predictor.latest(device="cpu")
s = "CC(=O)Nc1ccc(O)cc1"
print(model.profile(s)["buffer"]["logS"])
print(model.screen74(s)["p_ge_10_mg_L"])
print(model.temperature(s, [25, 37, 45], reference_logs=-2.0)["points"])
```

`Predictor(continuation="1.4")` 等价于显式选择新版。完整包的无参数 `Predictor()` 为兼容旧脚本仍选择 1.2，仅图模型包中自动选择 1.4。命令行和桌面默认使用 1.4。Windows 版命令行用 `Predict.cmd` 代替 `python -m molsol.cli`。

同一类型的独立实测记录可通过“本地校准”或 `--calibration` 导入，格式见 [示例表头](examples/measured-template.csv)。至少需要 12 个不同分子。程序检查连接结构、规范互变异构体及与原模型拟合、开发、校准样本的重合。校准只在本次运行中生效，不能用于专用筛选或温度曲线。实测熔点和中性 logP、单元酸碱的 pH 推演用法见 [1.3 说明](README-1.3.zh-CN.md)。

## 如何解读结果

| 留出实验 | 数量 | 对照 | 1.4 |
|---|---:|---:|---:|
| 同方案 10 mg/L，AUROC ↑ | 4,368 | 0.838 | **0.925** |
| 外部 NCATS 10 mg/L，AUROC ↑ | 2,239 | 0.856 | **0.886** |
| 同方案受限 Q，MAE ↓ | 4,368 | 0.351 | **0.224** |
| 纯水单点，变化量 MAE ↓ | 435 个分子 | 0.255 | **0.100** |
| 纯水双点，剔除两个实测点后的 MAE ↓ | 435 个分子 | 0.087 | **0.028** |

筛选对照为 1.3 动力学输出经单位换算后的排序或受限 Q。单点与无变化比较，双点与同一批剩余温度上的单点估计比较。温度区间仅由 14 个独立分子校准。10 mg/L 同方案与跨方案 AUROC 的优势不能单独归因于续训初始化。外部 1 mg/L 的概率校准误差较大。标称 90% 的 Q 区间在原方案覆盖 92.5%，在外部只覆盖 86.1%。

常规 logS 结果有升有降。1,718 条近年文献的综合 MAE 从 0.694 变为 0.696。新文献模式在 356 条条件未注明的记录上为 0.840，旧综合模式为 0.789。极低溶解度仍可能被高估。模型用于研究和初筛，不能替代实测。更多数据见 [常规终点](results/v14/traditional.csv)、[筛选指标](results/v14/thresholds.csv)、[温度指标](results/v14/temperature.csv) 和 [方法](docs/METHODS-1.4.zh-CN.md)。
