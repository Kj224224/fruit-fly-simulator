"""Whole-brain Drosophila connectome inference and zero-copy 3D visualization pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .data_loader import ConnectomeData, load_connectome
    from .lif_engine import BiophysicsParams, LIFEngine, SciPyLIFEngine, TorchLIFEngine

__all__ = [
    "BiophysicsParams",
    "ConnectomeData",
    "LIFEngine",
    "SciPyLIFEngine",
    "TorchLIFEngine",
    "load_connectome",
]


def __getattr__(name: str) -> Any:
    if name in ("ConnectomeData", "load_connectome"):
        from . import data_loader

        return getattr(data_loader, name)
    if name in ("BiophysicsParams", "LIFEngine", "SciPyLIFEngine", "TorchLIFEngine"):
        from . import lif_engine

        return getattr(lif_engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
