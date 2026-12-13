"""Declarative physical property calculators and unified property registry."""
from __future__ import annotations

import importlib
from typing import Any

from ..model import WannierModel
from .registry import PropertyRegistry, PropertySpec

_PROPERTY_MODULES = (
    ".electronic",
    ".transport",
    ".topology",
    ".magnetism",
    ".optics",
    ".quantum_geometry",
)


def get_default_registry() -> PropertyRegistry:
    """Construct a `PropertyRegistry` populated with all available property modules."""
    registry = PropertyRegistry()
    for mod_name in _PROPERTY_MODULES:
        try:
            mod = importlib.import_module(mod_name, package=__name__)
        except ImportError:
            continue
        reg_fn = getattr(mod, "register_properties", None)
        if callable(reg_fn):
            reg_fn(registry)
    return registry


def compute_property(name: str, model: WannierModel, **kwargs: Any) -> dict[str, Any]:
    """Compute a named property on `model` using the default registry."""
    return get_default_registry().run(name, model, **kwargs)


__all__ = [
    "PropertyRegistry",
    "PropertySpec",
    "compute_property",
    "get_default_registry",
]
