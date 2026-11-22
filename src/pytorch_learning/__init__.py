"""Reusable helpers for the pytorch-learning repository.

The package exposes a tiny, well-typed toolbox that the notebooks in
``notebooks/`` and the scripts in ``scripts/`` share, so that device
selection, seeding and model introspection stay consistent across the repo.
"""

from __future__ import annotations

from .utils import (
    available_backends,
    backend_versions,
    count_parameters,
    describe_module,
    describe_tensor,
    get_device,
    set_seed,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "available_backends",
    "backend_versions",
    "count_parameters",
    "describe_module",
    "describe_tensor",
    "get_device",
    "set_seed",
]
