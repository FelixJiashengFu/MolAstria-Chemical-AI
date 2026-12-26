#!/bin/bash
set -euo pipefail

# One-command macOS Apple Silicon setup for MolAstria Chemical AI.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is intended for macOS." >&2
  exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "Warning: PyTorch 2.13.0 official wheels require Apple Silicon (arm64) and macOS 14+." >&2
  echo "Detected architecture: $ARCH. See docs/APPLE.md for options." >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion)"
MAJOR="${MACOS_VER%%.*}"
if (( MAJOR < 14 )); then
  echo "Error: macOS 14.0 or newer is required for PyTorch 2.13.0 arm64 wheels (found $MACOS_VER)." >&2
  exit 1
fi

echo "==> Environment: macOS $MACOS_VER ($ARCH)"

if command -v uv >/dev/null 2>&1; then
  echo "==> Creating Python 3.12 virtual environment with uv"
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements-macos-arm64.txt
else
  PY="$(command -v python3.12 || true)"
  if [[ -z "$PY" ]]; then
    echo "Error: Python 3.12 not found. Install uv (https://docs.astral.sh/uv/) or Python 3.12 first." >&2
    exit 1
  fi
  echo "==> Creating Python 3.12 virtual environment with $PY"
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements-macos-arm64.txt
fi

echo "==> Checking pinned model files and fetching any missing weights"
.venv/bin/python download_model.py
.venv/bin/python verify.py

echo "==> Running local numerical parity check"
.venv/bin/python smoke_test.py

echo "==> Building dist/MolAstria.app launcher bundle"
.venv/bin/python tools/build_macos_app.py --overwrite

echo "==> Done! Launch with: open \"$ROOT/dist/MolAstria.app\""
