from __future__ import annotations

import importlib


def core_module(name: str):
    """Import a modelling module on first use, so light commands start quickly."""
    return importlib.import_module(f".ml.{name}", __package__)


def core_train():
    return core_module("api").train


def core_policy():
    """Resolve the core training-policy function."""
    return core_module("policy").resolve_training_policy
