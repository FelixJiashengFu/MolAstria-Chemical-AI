# Apple platform guide

> For 1.3, use the graph mode first. The desktop and CLI default to this mode. Existing Apple Silicon routing is preserved. No new physical Mac benchmark was run.

> The 1.2 release retains macOS routing and the launcher builder. Hardware numbers below describe 1.1. Only routing and bundle metadata were checked for 1.2 on the Windows build host. For CPU, try `python -m molsol.cli --mode compact --smiles "CCO"` first.

[Project overview](../README.md) · [简体中文](APPLE.zh-CN.md) · [Pinned macOS arm64 lockfile](../requirements-macos-arm64.txt)

MolAstria Chemical AI runs offline on **Apple Silicon Macs (macOS 14.0+, arm64, Python 3.12)**. Official `torch==2.13.0` wheels target `macosx_14_0_arm64` only, so macOS 13 and Intel Macs cannot install the pinned wheel directly.

## Quick start

Run the one-command bootstrap script from the repository root:

```bash
bash macos/setup_mac.sh
open dist/MolAstria.app
```

It verifies macOS 14+ / arm64, creates a Python 3.12 `.venv` (using `uv` if installed, otherwise `python3.12 -m venv`), installs [requirements-macos-arm64.txt](../requirements-macos-arm64.txt), downloads and SHA-256-verifies the 43 pinned model files (595.15 MiB), runs `smoke_test.py`, and builds a signed (ad-hoc) Retina `dist/MolAstria.app` launcher bundle with a native multi-size `.icns` icon.

To rebuild only the app bundle (for instance into `/Applications/MolAstria.app`):

```bash
.venv/bin/python tools/build_macos_app.py --overwrite
.venv/bin/python tools/build_macos_app.py --dest /Applications/MolAstria.app --overwrite
```

You can also store the downloaded model directory outside the checkout by setting `MOLASTRIA_MODEL_DIR` before running `download_model.py`, the CLI, or the desktop app.

## Historical benchmarks for 1.1

Measured on **Apple M2** (16 GiB unified memory, 4 performance cores + 4 efficiency cores, macOS 27.3, Python 3.12.16, PyTorch 2.13.0, RDKit 2026.09.1):

| Component | Batch | CPU (4t) | CPU (5t) | CPU (8t) | MPS (Metal) | Notes |
|---|---:|---:|---:|---:|---:|---|
| CheMeleon (2D) | 1 / 6 / 24 | **6.6 / 11.8 / 31.8 ms** | 7.4 / 11.7 / 32.7 ms | — | 7.0 / 23.8 / 330.4 ms | max abs diff `2.38e-7` |
| Monroe (3D GRIT) | 1 / 6 / 24 | **28.0 / 64.5 / 231.8 ms** | 26.8 / 61.0 / 240.6 ms | — | 35.8 / 135.3 / 894.3 ms | max abs diff `1.79e-6` |
| Fusion (gated) | 1 / 6 | **0.7 / 1.0 ms** | 0.8 / 1.3 ms | — | 2.1 / 17.1 ms | max abs diff `1.07e-6` |
| Fast neural (6 mol) | 6 | **24.1 ms** | — | — | 563.4 ms | CPU is ~23× faster |
| TabICLv2 (4 views) | 1 / 6 | 35.3s / 36.7s | 38.6s / 41.0s | **34.0s / 33.1s** | stalled > 60s (`amp=False`); stalled > 7m for 4 views (`amp=True`) | `amp=True` (1 view): `+0.0028 logS` drift |

End-to-end coumarin (`O=c1ccc2ccccc2o1`) verification:

| Route | Device | Predicted logS | Reference | Abs diff | Runtime |
|---|---|---:|---:|---:|---:|
| Precision 1.1 | `cpu` (baseline) | `-1.841120` | `-1.841118` | `2.8e-6` | `162.71s` |
| Precision 1.1 | `mps` (hybrid: encoders/fusion on Metal, TabICLv2 on CPU) | `-1.841119` | `-1.841118` | `7.92e-7` | `160.81s` |
| Fast 1.0 | `cpu` | `-2.001402` | `-2.001410` | `8.7e-6` | — |
| Fast 1.0 | `mps` | `-2.001407` | `-2.001410` | `2.9e-6` | — |

## Device routing policy

- **`--device auto` (default):** Selects CUDA when free VRAM > 4 GiB; otherwise stays on **CPU** on Apple Silicon with thread count tuned for P+E cores (`min(hw.ncpu, 8)` instead of the historical Windows 5-thread cap that spilled oddly onto one E-core).
- **`--device mps` (explicit):** Runs CheMeleon, Monroe, Fusion, FrozenReadout and Transfer on Metal (`mps`), while automatically routing **TabICLv2 to CPU** to avoid the MPS stall and AMP drift measured above.
- **Virtualized Apple Silicon guard:** Detects `VirtualMac` / `Virtual` CPU brand (PyTorch issue [#192934](https://github.com/pytorch/pytorch/issues/192934)) and emits a `RuntimeWarning` when explicit `mps` is requested.

## Desktop integration on macOS

- Native macOS font stack (`PingFang SC`, `Hiragino Sans GB`, `.AppleSystemUIFont`, `Helvetica Neue`) with zero Windows font lookup.
- Retina 2× brand icon and display-DPR-aware RDKit Cairo molecule rendering.
- Native macOS system menu bar (`Cmd+O` batch CSV, `Cmd+S` export result, `Cmd+R` report, `Cmd+Return` predict, `Cmd+1/2/3/4/5` switch mode, About dialog with platform & MPS status).
- Compact layout tuned to fit MacBook screens (`1080×790` pt) with zero vertical scrollbar.
- Device selector dropdown (`自动 (推荐 CPU)`, `CPU`, `MPS (Metal 混合)`) and `torch.mps.empty_cache()` cleanup when switching modes or devices.
- Save dialogs default to `~/Downloads` on macOS.
- Light appearance pinned via `QStyleHints.setColorScheme(Light)` so Dark Mode aqua popups stay legible.
- Architecture diagrams (`tools/draw_architecture.py`) and `results/report.html` include macOS font fallbacks.

## Limitations on other Apple platforms

- **Intel Macs (x86_64) / macOS 13 and older:** Official `torch==2.13.0` wheels are no longer published for macOS x86_64 or macOS < 14. Use conda-forge or run inference on a separate host.
- **iPadOS / iOS:** Not directly supported offline. The precision ensemble relies on C++ RDKit (including ETKDGv3 conformers), CatBoost, PyTorch Geometric GRIT (Monroe), and TabICLv2 with 595 MiB of weights. Mobile workflows should call a local Mac/server running `molsol` over a private network rather than bundling this stack.
