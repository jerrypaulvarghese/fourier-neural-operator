"""Crystal plasticity utilities built on top of the Fourier Neural Operator codebase."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing assistance only
    from .check_environment import check_torch as check_crystal_plasticity_environment
    from .data import CrystalPlasticityDataset, load_crystal_plasticity_dataset
    from .model import CrystalPlasticityFNO

__all__ = [
    "CrystalPlasticityDataset",
    "CrystalPlasticityFNO",
    "check_crystal_plasticity_environment",
    "load_crystal_plasticity_dataset",
]


def __getattr__(name: str):
    if name == "check_crystal_plasticity_environment":
        module = import_module("crystal_plasticity.check_environment")
        return getattr(module, "check_torch")
    if name in {"CrystalPlasticityDataset", "load_crystal_plasticity_dataset"}:
        module = import_module("crystal_plasticity.data")
        return getattr(module, name)
    if name == "CrystalPlasticityFNO":
        module = import_module("crystal_plasticity.model")
        return getattr(module, name)
    raise AttributeError(f"module 'crystal_plasticity' has no attribute {name!r}")
