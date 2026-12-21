"""Platform, device, threading and desktop UI helpers across macOS, Windows and Linux."""
from __future__ import annotations

import functools
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

MPS_NUMERICS_ISSUE_URL = "https://github.com/pytorch/pytorch/issues/192934"


def is_macos() -> bool:
    return sys.platform == "darwin"


def is_windows() -> bool:
    return sys.platform == "win32"


def is_apple_silicon() -> bool:
    return is_macos() and platform.machine() == "arm64"


def macos_version() -> tuple[int, int]:
    if not is_macos():
        return (0, 0)
    raw = platform.mac_ver()[0]
    parts = [int(p) for p in raw.split(".")[:2] if p.isdigit()]
    return (parts[0], parts[1] if len(parts) > 1 else 0) if parts else (0, 0)


def _sysctl(name: str) -> str | None:
    if not is_macos():
        return None
    try:
        return subprocess.check_output(
            ["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@functools.lru_cache(maxsize=1)
def mps_possibly_faulty() -> bool:
    """Detect virtualized Apple Silicon guests with known MPS numerics issues."""
    if not is_macos():
        return False
    brand = _sysctl("machdep.cpu.brand_string") or ""
    model = _sysctl("hw.model") or ""
    return "Virtual" in brand or model.startswith("VirtualMac")


def mps_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def mps_recommended_memory_bytes() -> int:
    try:
        import torch
    except ImportError:
        return 0
    api = getattr(torch, "mps", None)
    fn = getattr(api, "recommended_max_memory", None)
    if not callable(fn):
        return 0
    try:
        return int(fn())
    except Exception:
        return 0


def recommended_cpu_threads() -> int:
    """Return a conservative thread count tuned for each platform.

    Preserves the historical 5-thread setting on Windows/Linux. On Apple Silicon
    (where e.g. M2 pairs 4 performance cores with 4 efficiency cores), avoiding
    an odd spill onto a single E-core improves barrier-heavy workloads.
    """
    if not is_macos():
        return 5
    raw_total = _sysctl("hw.ncpu")
    total = int(raw_total) if raw_total and raw_total.isdigit() else (os.cpu_count() or 4)
    return max(1, min(total, 8))


def resolve_device(device: str = "auto") -> tuple[str, str]:
    """Resolve requested compute device to (torch_device, tabicl_device).

    Benchmarks on Apple M2 (16 GiB unified memory, PyTorch 2.13.0) show that
    CPU outperforms MPS on every small-graph encoder/fusion branch and avoids
    TabICLv2's severe MPS slowdown with ``use_amp=False`` (and minor drift with
    ``use_amp=True``). Therefore ``auto`` stays on CPU on Apple Silicon while
    explicit ``mps`` runs encoders/fusion/readouts on Metal and keeps TabICLv2
    on CPU for numerical parity and responsiveness.
    """
    import torch

    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device: {device!r}")

    if device == "auto":
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 4 * 2**30:
            torch.cuda.set_per_process_memory_fraction(0.64)
            return "cuda", "cuda"
        return "cpu", "cpu"

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        torch.cuda.set_per_process_memory_fraction(0.64)
        return "cuda", "cuda"

    if device == "mps":
        if not mps_available():
            raise RuntimeError("MPS (Apple Silicon Metal) is unavailable.")
        if mps_possibly_faulty():
            warnings.warn(
                "MPS appears to run on virtualized Apple Silicon where PyTorch "
                f"can return incorrect results ({MPS_NUMERICS_ISSUE_URL}).",
                RuntimeWarning,
                stacklevel=2,
            )
        return "mps", "cpu"

    return "cpu", "cpu"


def empty_accelerator_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and mps_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def available_device_options() -> list[tuple[str, str]]:
    """Return UI-friendly (label, device_value) entries for the current host."""
    import torch

    options: list[tuple[str, str]] = []
    if torch.cuda.is_available():
        options.append(("自动 (优先 CUDA)", "auto"))
        options.append(("CUDA GPU", "cuda"))
        options.append(("CPU", "cpu"))
    elif is_apple_silicon():
        options.append(("自动 (推荐 CPU)", "auto"))
        options.append(("CPU", "cpu"))
        if mps_available():
            options.append(("MPS (Metal 混合)", "mps"))
    else:
        options.append(("自动", "auto"))
        options.append(("CPU", "cpu"))
        if mps_available():
            options.append(("MPS (Metal 混合)", "mps"))
    return options


def ui_font_families() -> str:
    if is_macos():
        return '"PingFang SC","Hiragino Sans GB",".AppleSystemUIFont","Helvetica Neue"'
    if is_windows():
        return '"Microsoft YaHei UI","Microsoft YaHei"'
    return '"Noto Sans CJK SC","WenQuanYi Zen Hei","PingFang SC",sans-serif'


def default_save_dir() -> Path:
    if is_macos():
        downloads = Path.home() / "Downloads"
        if downloads.is_dir():
            return downloads
    return Path.home()


def platform_summary() -> str:
    if is_macos():
        ver = ".".join(map(str, macos_version()))
        chip = _sysctl("machdep.cpu.brand_string") or platform.machine()
        mps = "可用" if mps_available() else "不可用"
        if mps_available() and mps_possibly_faulty():
            mps = "可用 (虚拟化警告)"
        return f"macOS {ver} · {chip} · MPS {mps}"
    return f"{platform.system()} {platform.release()} · {platform.machine()}"
