"""Small, dependency-light helpers shared by the notebooks and scripts.

The surface is intentionally tiny so that every helper can be reused from a
Jupyter notebook, a standalone script or a test file without pulling in extra
third-party packages.  Only ``torch`` is imported at module level (plus the
standard library); ``numpy`` is imported lazily inside :func:`set_seed`.
"""

from __future__ import annotations

import platform
import random

import torch
from torch import nn

__all__ = [
    "available_backends",
    "backend_versions",
    "count_parameters",
    "describe_module",
    "describe_tensor",
    "get_device",
    "set_seed",
]


def _mps_available() -> bool:
    """Return whether the MPS backend exists and is usable."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _xpu_available() -> bool:
    """Return whether the XPU backend exists and is usable."""
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def get_device(prefer: str | None = None) -> torch.device:
    """Resolve the device that should be used for computation.

    The automatic order is ``cuda`` -> ``mps`` -> ``xpu`` -> ``cpu``.

    Args:
        prefer: Optional backend name (``"cuda"``, ``"mps"``, ``"xpu"`` or
            ``"cpu"``) that overrides the automatic selection.

    Returns:
        The resolved :class:`torch.device`.
    """
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_available():
        return torch.device("mps")
    if _xpu_available():
        return torch.device("xpu")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Seed every random source that matters for reproducible experiments.

    Seeds Python's :mod:`random`, NumPy's legacy global generator and PyTorch
    (including the CUDA and XPU generators when those backends are present).
    """
    random.seed(seed)

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy ships with torch on all platforms
        np = None
    if np is not None:
        np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if _xpu_available():
        torch.xpu.manual_seed(seed)


def describe_tensor(t: torch.Tensor) -> str:
    """Return a one-line, human-readable summary of a tensor."""
    return f"Tensor(shape={tuple(t.shape)}, dtype={t.dtype}, device={t.device}, numel={t.numel()})"


def count_parameters(module: nn.Module) -> int:
    """Return the number of trainable parameters of a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def describe_module(module: nn.Module) -> str:
    """Return a one-line, human-readable summary of an ``nn.Module``."""
    total = sum(p.numel() for p in module.parameters())
    trainable = count_parameters(module)
    first = next(module.parameters(), None)
    device = str(first.device) if first is not None else "n/a"
    return f"{module.__class__.__name__}(trainable={trainable:,}, total={total:,}, device={device})"


def available_backends() -> dict[str, bool]:
    """Return availability flags for the known compute backends."""
    return {
        "cuda": bool(torch.cuda.is_available()),
        "mps": _mps_available(),
        "xpu": _xpu_available(),
    }


def backend_versions() -> dict[str, str]:
    """Return version strings for the compute backends.

    The value is an empty string when the backend is not available.  For MPS the
    reported version is the macOS product version, since the backend itself does
    not expose one.
    """
    versions: dict[str, str] = {"cuda": "", "mps": "", "xpu": ""}

    cuda = getattr(torch.version, "cuda", None)
    if cuda:
        versions["cuda"] = str(cuda)

    if versions["mps"] == "" and _mps_available():
        versions["mps"] = platform.mac_ver()[0] or "available"

    xpu = getattr(torch.version, "xpu", None)
    if xpu:
        versions["xpu"] = str(xpu)

    return versions
