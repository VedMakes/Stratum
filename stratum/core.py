from __future__ import annotations

import importlib
import sys
from pathlib import Path


def core_module(name: str):
    """Import an MLProj module in editable and installed layouts."""
    try:
        return importlib.import_module(f"MLProj.{name}")
    except ModuleNotFoundError:
        package_root = Path(__file__).resolve().parents[1]
        parent = str(package_root.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        return importlib.import_module(f"{package_root.name}.{name}")


def core_train():
    return core_module("api").train


def core_policy():
    """Resolve the core training-policy function."""
    return core_module("policy").resolve_training_policy
