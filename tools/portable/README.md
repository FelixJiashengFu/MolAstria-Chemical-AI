# Windows x64 CPU archive

This unsigned Windows package includes the six conventional 1.4 estimates, the pH 7.4 screen, water temperature curves, both optional lab panels and the 1.3 comparison. It requires no Python installation. Extract it fully before using **Open MolAstria.cmd**. Use **Check.cmd** for a manifest audit and offline inference tests. The CPU package does not include the earlier 1.0–1.2 or CUDA paths.

The Python client and the array version have different model-file hashes. Both implement the same 1.3 and 1.4 transformations. The 19 extension assets use the original arrays in both packages. The Windows package uses NumPy for the frozen graph encoder, batch-normalized residual networks and symmetric trees. The tree exporter reads numeric splits and verifies each converted model against the native evaluator. The complete application is then compared against the saved forecasts. The comparison is a test of numerical implementation, not new evidence of predictive accuracy.

## Third-party library sources and replacement

The Windows runtime uses separate, dynamically loaded Qt Base, Qt SVG, PySide6 and Shiboken6 libraries from 6.12.1. [Source archives, notices and build instructions](https://github.com/FelixJiashengFu/MolAstria-Chemical-AI/releases/download/v1.3.0/MolAstria-Chemical-AI-1.3.0-Library-Sources.zip) are available alongside the Windows download. The runtime includes LGPL v3 and GPL v3 texts. Cairo 1.18.6 sources and notices are included in the same source archive.

You may replace those libraries with modified, compatible builds, and debug modifications to them. Close MolAstria and replace the corresponding files under `runtime/packages/PySide6` or `runtime/packages/shiboken6` in a working copy, preserving the Python 3.12 x64 ABI and plugin layout. Launch with `Open MolAstria.cmd`. The archive integrity checker will report changed files. It does not control startup.

## Rebuild from the full application

Use a new destination outside this repository. On Windows, prepare a Python 3.12 environment with the pinned full dependencies. The full application archive must contain the original 1.3 and 1.4 model files. Pass an input folder containing the unmodified [official CPython 3.12.10 embeddable x64 ZIP](https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip), [LGPL-3.0.txt](https://www.gnu.org/licenses/lgpl-3.0.txt) and [GPL-3.0.txt](https://www.gnu.org/licenses/gpl-3.0.txt). The build checks the ZIP SHA-256 and matches each selected wheel file against its installed RECORD. It never downloads an alternative package.

```powershell
python -B tools/portable/runtime.py ../windows-cpu ../inputs
python -B tools/portable/export.py ../windows-cpu/.models
python -B tools/portable/client.py ../windows-cpu
../windows-cpu/runtime/python.exe -I -B -X utf8 tools/portable/desktop_smoke.py
Set-Location ../windows-cpu
./runtime/python.exe -I -B -X utf8 verify.py
./runtime/python.exe -I -B -X utf8 -m unittest discover -s tests
```

Qt, Shiboken and the other native libraries stay separate from the application code. The runtime uses an isolated search path. See the included notices and review all upstream terms before any redistribution. The packaged Windows executable is the Python interpreter with a launcher script. There is no new signing certificate or automatic updater.

## 中文说明

1.4 包含温度曲线、pH 7.4 筛选和 1.3 对照。完整解压后双击 **Open MolAstria.cmd**。如需检查权重和程序，可双击 **Check.cmd**。本包使用内置的 CPU 运行环境，保留本征校正、物性输入、pH 推演和本地校准。解压目录包含运行库和许可说明，不会向系统 Python 安装依赖。Windows 包未额外进行数字签名。
