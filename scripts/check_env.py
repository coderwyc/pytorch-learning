#!/usr/bin/env python3
"""Verify that the local PyTorch learning environment is usable.

Usage::

    python scripts/check_env.py          # human readable report
    python scripts/check_env.py --quiet  # single PASS/FAIL line

The script never raises: a missing dependency produces a friendly FAIL message
and exit status 1 instead of a traceback.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_LINE = "=" * 72
_THIN = "-" * 72
_TITLE = "PyTorch Learning - Environment Check"


def _fail(message: str, quiet: bool) -> int:
    """Print a failure and return the process exit code."""
    if quiet:
        print(f"FAIL: {message}")
    else:
        print(_LINE)
        print(f" {_TITLE}")
        print(_LINE)
        print(f"[FAIL] {message}")
        print("Hint: install the dependencies with `uv pip install -r requirements.txt`.")
        print(_LINE)
    return 1


def _numpy_version() -> str:
    """Return the installed NumPy version, or a placeholder."""
    try:
        import numpy
    except Exception:
        return "not installed"
    return numpy.__version__


def _platform_line() -> str:
    """Return a readable description of the host platform."""
    system = platform.system() or "unknown"
    release = platform.release() or "unknown"
    machine = platform.machine() or "unknown"
    return f"{system}-{release}-{machine}"


def _backend_lines(available: dict[str, bool], versions: dict[str, str]) -> list[str]:
    """Return one formatted line per known compute backend."""
    notes = {
        "npu": "Ascend NPU backend (torch_npu not installed or no visible card)",
        "cuda": "CUDA runtime shipped with the torch build",
        "mps": "Apple Metal Performance Shaders",
        "xpu": "Intel XPU backend",
    }
    lines: list[str] = []
    for name in ("npu", "cuda", "mps", "xpu"):
        ok = available.get(name, False)
        state = "yes" if ok else "no "
        version = versions.get(name, "")
        detail = f"  ({version})" if version else ""
        if not ok:
            detail = f"  ({notes[name]} not available)"
        lines.append(f"  {name:<6}: {state}{detail}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Run the environment check and return the process exit code."""
    parser = argparse.ArgumentParser(description="Check the local PyTorch learning environment.")
    parser.add_argument("--quiet", action="store_true", help="print only a single PASS/FAIL line")
    args = parser.parse_args(argv)

    try:
        import torch
    except Exception as exc:
        return _fail(f"torch is not importable ({type(exc).__name__}: {exc})", args.quiet)

    try:
        from pytorch_learning.utils import available_backends, backend_versions, get_device
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return _fail(f"pytorch_learning is not importable ({reason})", args.quiet)

    try:
        available = available_backends()
        versions = backend_versions()
        device = get_device()
    except Exception as exc:
        return _fail(f"backend detection failed ({type(exc).__name__}: {exc})", args.quiet)

    try:
        ones = torch.ones(4, 4, device=device)
        ramp = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
        sanity = float((ones @ ramp).sum().item())
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return _fail(f"sanity computation on {device} failed ({reason})", args.quiet)

    torch_version = getattr(torch, "__version__", "unknown")
    if args.quiet:
        flags = ",".join(f"{name}={'on' if ok else 'off'}" for name, ok in available.items())
        print(f"PASS: torch {torch_version}, device {device}, [{flags}]")
        return 0

    print(_LINE)
    print(f" {_TITLE}")
    print(_LINE)
    print(f"Python       : {platform.python_version()}")
    print(f"Executable   : {sys.executable}")
    print(f"Platform     : {_platform_line()}")
    print(f"Torch        : {torch_version}")
    print(f"NumPy        : {_numpy_version()}")
    print(_THIN)
    print("Backends:")
    for line in _backend_lines(available, versions):
        print(line)
    print(_THIN)
    print(f"Device       : {device}")
    print(f"Sanity check : (ones(4,4) @ arange(16).reshape(4,4)).sum() = {sanity}")
    print("Result       : PASS")
    print(_LINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
