"""Build a native macOS MolAstria.app launcher bundle with Retina .icns icon.

Uses the repository's existing .venv and .models (no duplicate 1+ GiB copy).
Runs on macOS with built-in sips, iconutil and ad-hoc codesign.
"""
from __future__ import annotations

import argparse
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ICON_SIZES = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]


def render_master_icon(png_path: Path, size: int = 1024) -> None:
    """Render the exact MolAstria brand mark to a high-res transparent PNG."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from molsol.desktop import brand

    app = QApplication.instance() or QApplication([])
    _ = app
    pm = brand(size=size, dpr=1)
    if not pm.save(str(png_path), "PNG"):
        raise RuntimeError(f"Failed to save icon PNG to {png_path}")


def build_icns(dest_icns: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        master = tmp_dir / "master.png"
        render_master_icon(master, 1024)
        iconset = tmp_dir / "MolAstria.iconset"
        iconset.mkdir()
        for filename, px in ICON_SIZES:
            target = iconset / filename
            subprocess.run(
                ["sips", "-z", str(px), str(px), str(master), "--out", str(target)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(dest_icns)],
            check=True,
        )


def make_info_plist(version: str) -> dict:
    return {
        "CFBundleDevelopmentRegion": "zh_CN",
        "CFBundleDisplayName": "MolAstria Chemical AI",
        "CFBundleExecutable": "MolAstria",
        "CFBundleIconFile": "MolAstria",
        "CFBundleIdentifier": "ai.molastria.chemicalai",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "MolAstria",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSApplicationCategoryType": "public.app-category.education",
        "LSMinimumSystemVersion": "14.0",
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": True,
    }


def make_launcher(repo_root: Path, python_path: Path) -> str:
    root_q = shlex.quote(str(repo_root))
    py_q = shlex.quote(str(python_path))
    return f"""#!/bin/bash
set -euo pipefail
export LANG="${{LANG:-zh_CN.UTF-8}}"
export LC_ALL="${{LC_ALL:-zh_CN.UTF-8}}"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

REPO_ROOT={root_q}
PY={py_q}
DEFAULT_DIR="$REPO_ROOT/.models"
if [[ -f "$REPO_ROOT/artifacts/model.json" ]]; then DEFAULT_DIR="$REPO_ROOT"; fi
MODEL_DIR="${{MOLASTRIA_MODEL_DIR:-$DEFAULT_DIR}}"

alert() {{
  /usr/bin/osascript -e "display alert \\"MolAstria Chemical AI\\" message \\"$1\\" as critical" >/dev/null 2>&1 || true
}}

if [[ ! -x "$PY" ]]; then
  alert "未找到 Python 虚拟环境：$PY。请先运行 macos/setup_mac.sh。"
  exit 1
fi

if [[ ! -f "$MODEL_DIR/v13/model.json" || ! -f "$MODEL_DIR/v14/model.json" ]]; then
  alert "缺少 1.4 或其依赖的 1.3 权重。请完整解压本地应用和模型包。"
  exit 1
fi

cd "$REPO_ROOT"
exec "$PY" -m molsol.desktop "$@"
"""


def build_app(dest: Path, python_path: Path, sign: bool = True, overwrite: bool = False) -> Path:
    if sys.platform != "darwin":
        raise RuntimeError("MolAstria.app bundle generation is only supported on macOS.")
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"{dest} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(dest)

    from molsol import __version__

    macos_dir = dest / "Contents" / "MacOS"
    res_dir = dest / "Contents" / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    plist_path = dest / "Contents" / "Info.plist"
    with plist_path.open("wb") as f:
        plistlib.dump(make_info_plist(__version__), f, sort_keys=True)

    launcher = macos_dir / "MolAstria"
    launcher.write_text(make_launcher(ROOT, python_path), encoding="utf-8")
    launcher.chmod(0o755)

    build_icns(res_dir / "MolAstria.icns")

    if sign:
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(dest)], check=True)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "dist" / "MolAstria.app")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv" / "bin" / "python")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-sign", action="store_true")
    args = parser.parse_args()
    out = build_app(args.dest.expanduser().resolve(), args.python.expanduser().resolve(),
                    sign=not args.no_sign, overwrite=args.overwrite)
    print(f"Built macOS app bundle: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
