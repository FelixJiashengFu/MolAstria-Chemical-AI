# MolAstria Chemical AI 1.3.0

[GitHub v1.3.0](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/tag/v1.3.0) · [Windows 免安装版](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Windows-x64.zip) · [Python 轻量包](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Graph.zip) · [Python 完整包](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Full.zip) · [Hugging Face 权重](https://huggingface.co/felixfufu723/MolAstria-Chemical-AI/tree/v1.3.0)

[English](README.md) · [离线验证报告](results/report-1.3.html) · [数值表](results/v13/metrics.csv) · [来源及许可](ATTRIBUTION.md) · [历史版本 1.2](README-1.2.zh-CN.md)

输入一个小分子的 SMILES，在本机估计水溶解度。1.3 用一次分子图编码计算五项结果，每项附带以 90% 为目标的预测区间、三条相应类型的实测近邻、分子量和浓度换算。只输入结构时不需要熔点、logP、pKa 或三维构象。

![1.3 桌面程序，右上角可切换五项预测](docs/figures/desktop-1.3.png)

## 选择要估计的量

| 选项 | 用在什么情况下 | 主要限制 |
|---|---|---|
| `auto` 综合水相 | 没有指定实验条件时初筛 | 综合常规水相、文献水相及近中性测定，混合权重由结构决定 |
| `water` 常规水相 | 与 AqSolDBc、EPA 水溶解度记录比较 | 来源不全是严格纯水。纯水面板的平均误差高于 1.2 |
| `buffer` 近中性缓冲液 | 近中性 pH 或缓冲条件 | 结果并非某一个精确 pH、离子强度或缓冲配方的预测 |
| `intrinsic` 本征 S₀ | 未电离形态的溶解度初筛 | 同时返回专用模型原值、水相校正结果和权重。水相权重高时尤需实测 |
| `kinetic` 动力学 | 明确采用动力学测定的实验 | 时间、混合和检测流程未统一，不能代替平衡测量 |

结构范围为含碳、净电荷为零、3 至 70 个重原子的单组分分子。不自动去盐，也不接受自由基、同位素标记或混合物。温度、晶型、电离和测量条件都可能改变实测值。模型会高估部分极难溶分子。结果仅供研究筛选。

## 在本机运行

**Windows x64**　下载并完整解压免安装版，双击 `Open MolAstria.cmd` 即可在 CPU 上使用，`Check.cmd` 可核验安装。此包未额外签名，内置 Python，无需另装 PyTorch。另提供[第三方库源码及许可说明](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Library-Sources.zip)。

**Python 3.12**　轻量包附带 30 个 1.3 推理文件，完整包附带全部 72 个模型文件。GitHub 自动生成的源码归档不含模型。从源码安装时，在独立 Python 环境执行以下命令。

```bash
git clone --branch v1.3.0 https://github.com/FelixJiashengFu/MolAstria-Chemical-AI.git
cd MolAstria-Chemical-AI
python -m pip install -r requirements.txt
python download_model.py
python verify.py
python smoke_test.py
```

下方命令适用于已解压的 Python 轻量包。Windows 用户可创建同目录的 `.venv` 后双击 `Open MolAstria 1.3.cmd`，也可用环境变量 `MOLASTRIA_ENV` 指向现有的虚拟环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-graph.txt PySide6-Essentials==6.12.1
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe start_desktop.py
```

轻量分发包只包含 1.3。若需要旧版精细和三维模式，请使用完整分发包，安装 `requirements.txt` 及桌面依赖。可选的 `requirements-win.txt` 固定了 Windows x64 CUDA 12.6 环境。Apple Silicon 支持路径沿用 1.2，本轮未做 Mac 真机测试。运行时不会自动访问网络。可通过 `MOLASTRIA_MODEL_DIR` 指定权重目录。

```bash
python -m molsol.cli --smiles "O=c1ccc2ccccc2o1"
python -m molsol.cli --endpoint buffer --target-mg-l 100 --smiles "O=c1ccc2ccccc2o1"
python -m molsol.cli --endpoint all --csv examples.csv --out five-views.csv
```

输入 CSV 使用 UTF-8，至少包含 `SMILES`，可选 `id`。输出必须用新的文件名。返回码 2 可表示存在不支持的结构，结果表中仍保留错误行。原始 `logS` 表示 mol/L 数值的十进对数。`interval_vs_target` 取值 above、below 或 overlaps，比较整个区间与目标浓度。它不是达到目标的概率。

```python
from molsol.predict import Predictor

model = Predictor(device="auto", continuation="1.3")
profile = model.profile("O=c1ccc2ccccc2o1")
for name, row in profile.items():
    if "error" in row:
        raise ValueError(row["message"])
    print(name, row["logS"], row["lower90"], row["upper90"])
    print(row["neighbors"][0], row["warnings"])
```

完整安装中，Python 的无参数 `Predictor()` 保持 1.2 旧行为。轻量包默认使用 1.3。为避免歧义，建议显式传入版本。命令行和桌面默认使用 1.3。完整版原有命令 `--mode compact`、`--mode precision`、`--version 1.1`、`--original` 和 `--mode fast` 仍可单独使用。1.3 的香豆素综合水相示例约为 −1.733 logS。

## 需要额外数据的三种功能

**本征估计与物性辅助**　1.3 本征结果同时保留 `intrinsic_direct_logS`、`intrinsic_transfer_logS` 及专用模型权重 `intrinsic_support`。另有独立的熔点和中性辛醇/水 logP 时，可使用物性辅助估计。不能用 logD 替代 logP。以下值仅演示输入格式。

```bash
python -m molsol.cli --endpoint intrinsic --smiles "CC(=O)Oc1ccccc1C(=O)O" --mp-c 135 --logp 1.2
python -m molsol.cli --endpoint intrinsic --smiles "CC(=O)Oc1ccccc1C(=O)O" --ionization acid --pka 3.5 --pka-span 0.2 --ph 4.1
```

**理想 pH 推演**　指定单元酸或单元碱。碱应输入其共轭酸的 pKa。以结构模型的本征输出为起点，酸用 pH − pKa，碱用 pKa − pH，记为 d。加上 log₁₀(1 + 10ᵈ) 得到理想情景。固相变化、成盐、聚集和活度偏离会使公式不适用。阴影是敏感性范围，不具备 90% 覆盖承诺。桌面可导出 pH 0 到 14 的 141 个点。不会自动套用物性辅助或本地校正结果。

**本地校准**　已有至少 12 条同一测量类型、实验条件一致的独立观测时，可按[空白模板](examples/measured-template.csv)填写 `SMILES,observed_logS,endpoint`。单位必须是 log₁₀(mol/L)。不要填写模型输出。CSV 如果包含 endpoint 列，每行必须与所选测量类型一致。约三分之一的记录估计整体偏差，剩余至少 9 条用于校准区间。小样本分位数不稳定，建议 45 条以上。

```bash
python -m molsol.cli --endpoint buffer --calibration measured.csv --csv examples.csv --out calibrated.csv
```

校准按结构与互变异构体排重，拒绝与原模型拟合、开发、校准区重合的实测表。查询命中本地参考表时，只保留原预测。其余行保留原值并附加 `local_logS` 等字段。校准参数只保存在当前会话内。不同实验室或测量条件之间不能保证迁移有效。

## 如何看验证结果

![按面板展示 MAE 变化和按骨架重采样的区间](results/v13/comparison.zh-CN.png)

- 在新留出的 2,105 个 Biogen 分子上，近中性缓冲液结果的 MAE 从 0.711 降至 0.557 logS，误差大于 2 的从 69 个降至 10 个。R² 接近零，排序能力有限。
- 近年文献 1,718 个分子上的 MAE 从 0.685 变为 0.694。新增纯水 53 个分子上的误差从 0.883 变为 0.958，覆盖率从 79.2% 提升到 84.9%。旧版仍适合对照。
- ChEMBL 本征面板的专用模型误差为 1.410，经跨终点校正后为 0.664。这是观察首轮结果后作出的改进，只能当作回测。另留出的 43 个 QsarDB 分子上，1.2、专用模型和校正模型分别为 0.881、0.734 和 0.823，校正模型相对 1.2 的差异区间跨零。
- SolCbio3 874 条历史记录上的 MAE 分别为 1.2 的 0.805、1.3 专用模型的 0.765、结构校正版的 0.815。使用额外两项物性时为 0.702，辅助区间只覆盖 75.7%。请按实际可得的输入条件比较。

另见[方法、训练参数和分区审计](docs/METHODS-1.3.zh-CN.md)、[浓度筛选与排序](results/v13/screening.csv)和[离线验证报告](results/report-1.3.html)。Biogen 的 Spearman 秩相关系数从 0.660 下降至 0.613。[独立复跑](results/v13/reproduction.csv)中，12 个面板的 MAE 最大变化小于 0.004 logS。旧版 v1.2.0 仍可下载。
