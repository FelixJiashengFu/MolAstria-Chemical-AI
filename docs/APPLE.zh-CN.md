# Apple 平台适配指南

> 1.3 桌面和命令行默认使用分子图模型。保留 Apple Silicon 设备选择，本轮没有 macOS 真机验证。

> 1.2 保留了该平台的设备路由和启动包构建脚本。下文实测数字属于 1.1。本次验证了路由和启动包元数据，没有在 macOS 上重测 1.2。CPU 推荐先运行 `python -m molsol.cli --mode compact --smiles "CCO"`。

[项目总览](../README.zh-CN.md) · [English](APPLE.md) · [macOS arm64 锁定依赖](../requirements-macos-arm64.txt)

MolAstria Chemical AI 支持在 **Apple Silicon Mac（macOS 14.0+，arm64，Python 3.12）** 上完整离线运行。由于官方 `torch==2.13.0` 仅提供 `macosx_14_0_arm64` 轮子，macOS 13 及 Intel Mac 无法直接安装当前锁定版本。

## 快速启动

在仓库根目录执行一键脚本即可完成安装、校验与 `.app` 启动包构建：

```bash
bash macos/setup_mac.sh
open dist/MolAstria.app
```

脚本会检查 macOS 14+ / arm64，创建 Python 3.12 `.venv`（有 `uv` 时优先使用），安装 [requirements-macos-arm64.txt](../requirements-macos-arm64.txt)，匿名下载并校验 43 个固定权重文件（595.15 MiB），运行 `smoke_test.py`，最后使用系统内置 `sips` / `iconutil` / `codesign` 生成带多尺寸 Retina `.icns` 图标的 `dist/MolAstria.app`（引用当前仓库的 `.venv` 与 `.models`，不额外复制 1+ GiB 依赖）。

如需单独重建或安装到 `/Applications`：

```bash
.venv/bin/python tools/build_macos_app.py --overwrite
.venv/bin/python tools/build_macos_app.py --dest /Applications/MolAstria.app --overwrite
```

可通过环境变量 `MOLASTRIA_MODEL_DIR` 将模型目录放在仓库外部（对下载脚本、CLI 和桌面端均生效）。

## 1.1 的历史 Apple M2 实测数据

测试平台：**Apple M2**（16 GiB 统一内存，4 性能核 + 4 能效核，macOS 27.3，Python 3.12.16，PyTorch 2.13.0，RDKit 2026.09.1）。

| 模块 | 批量 | CPU (4 线程) | CPU (5 线程) | CPU (8 线程) | MPS (Metal) | 备注 |
|---|---:|---:|---:|---:|---:|---|
| CheMeleon (2D) | 1 / 6 / 24 | **6.6 / 11.8 / 31.8 ms** | 7.4 / 11.7 / 32.7 ms | — | 7.0 / 23.8 / 330.4 ms | 最大绝对误差 `2.38e-7` |
| Monroe (3D GRIT) | 1 / 6 / 24 | **28.0 / 64.5 / 231.8 ms** | 26.8 / 61.0 / 240.6 ms | — | 35.8 / 135.3 / 894.3 ms | 最大绝对误差 `1.79e-6` |
| Fusion (门控) | 1 / 6 | **0.7 / 1.0 ms** | 0.8 / 1.3 ms | — | 2.1 / 17.1 ms | 最大绝对误差 `1.07e-6` |
| Fast 神经分支 (6 分子) | 6 | **24.1 ms** | — | — | 563.4 ms | CPU 快约 23 倍 |
| TabICLv2 (4 视图) | 1 / 6 | 35.3s / 36.7s | 38.6s / 41.0s | **34.0s / 33.1s** | `amp=False` >60s 超时；`amp=True` 4 视图 >7min 未返回 | 单视图 `amp=True` 漂移 `+0.0028 logS` |

香豆素（`O=c1ccc2ccccc2o1`）端到端核验：

| 模式 | 设备 | 预测 logS | 参考值 | 绝对偏差 | 耗时 |
|---|---|---:|---:|---:|---:|
| 1.1 精细 | `cpu`（基线） | `-1.841120` | `-1.841118` | `2.8e-6` | `162.71s` |
| 1.1 精细 | `mps`（混合：编码器/融合走 Metal，TabICLv2 走 CPU） | `-1.841119` | `-1.841118` | `7.92e-7` | `160.81s` |
| 1.0 快速 | `cpu` | `-2.001402` | `-2.001410` | `8.7e-6` | — |
| 1.0 快速 | `mps` | `-2.001407` | `-2.001410` | `2.9e-6` | — |

## 设备调度策略

- **`--device auto`（默认）**：仅在 CUDA 可用且空闲显存 > 4 GiB 时选用 GPU；在 Apple Silicon 上保持走 **CPU**，并将线程数调优为 `min(hw.ncpu, 8)`（避免原 Windows 默认 5 线程在 M2 上奇偶跨核造成屏障拖慢）。
- **`--device mps`（显式指定）**：将 CheMeleon、Monroe、融合网络及快速模式神经模块放上 Metal，同时自动把 **TabICLv2 保留在 CPU**，避免上述卡顿和 AMP 精度漂移。
- **虚拟化 Apple Silicon 保护**：检测 `VirtualMac` / `Virtual` 机型（对应 PyTorch issue [#192934](https://github.com/pytorch/pytorch/issues/192934)），在显式请求 `mps` 时发出 `RuntimeWarning`。

## macOS 桌面端体验优化

- 字体栈切换为 `PingFang SC` / `Hiragino Sans GB` / `.AppleSystemUIFont` / `Helvetica Neue`，避免 Windows 字体路径检索和缺失字体别名扫描耗时。
- 品牌图标与 RDKit Cairo 分子结构图按屏幕 DPR 进行 **2× Retina** 高清渲染。
- 原生 macOS 顶部菜单栏：`Cmd+O` 批量导入、`Cmd+S` 导出、`Cmd+R` 对照报告、`Cmd+Return` 预测、`Cmd+1/2/3/4/5` 切换模式，以及包含系统与 MPS 状态的「关于」弹窗。
- 窗口尺寸收紧至 `1080×790` pt，MacBook 屏幕上完整显示、零右侧滚动条，修复“拟合结构”跨行断开问题。
- 新增计算设备下拉框（`自动 (推荐 CPU)` / `CPU` / `MPS (Metal 混合)`），切换模式或设备时调用 `torch.mps.empty_cache()` 释放缓存。
- 保存对话框在 macOS 上默认打开 `~/Downloads`；锁定浅色外观以兼容深色模式弹窗对比度。
- `tools/draw_architecture.py` 与 `results/report.html` 已补充 macOS 原生中英文字体回退。

## 其他 Apple 平台的客观边界

- **Intel Mac（x86_64）/ macOS 13 及更早版本**：官方不再发布对应 `torch==2.13.0` 预编译轮子，建议改用 conda-forge 或远端推理主机。
- **iPadOS / iOS**：暂不支持离线端侧直跑。精细模式依赖 RDKit C++（含 ETKDGv3 三维构象）、CatBoost、PyG GRIT（Monroe）与 TabICLv2 及 595 MiB 权重；若需在 iPad/iPhone 使用，更适合通过局域网访问本地 Mac 运行的推理服务。
