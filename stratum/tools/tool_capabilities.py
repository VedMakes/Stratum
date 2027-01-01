from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .. import __version__
from ..common import json_safe
from ..core import core_module
from ..session import SCHEMA_VERSION
from .tool_train import MAX_TUNING_TIMEOUT_SECONDS, MAX_TUNING_TRIALS


def _installed_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def run_capabilities(
    model: str | None = None, task: str | None = None, metric: str | None = None,
    metric_direction: str | None = None, search_space: dict | None = None,
    search_space_mode: str = "replace", params: dict | None = None,
) -> dict:
    registry, api = core_module("registry"), core_module("api")
    result = {
        "server_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "models": {
            name: {
                "tasks": list(spec.tasks), "aliases": list(spec.aliases),
                "installed_version": _installed_version(spec.distribution),
            }
            for name, spec in registry.MODEL_SPECS.items()
        },
        "tuning_limits": {"n_trials": MAX_TUNING_TRIALS, "timeout_seconds": MAX_TUNING_TIMEOUT_SECONDS},
    }
    if all(value is None for value in (model, task, metric, metric_direction, search_space, params)):
        return result
    if task is None or (model is None and (search_space is not None or params is not None)):
        return {"error": "Checking a request needs task, plus model when search_space or params is given."}
    # Build the model exactly as training would, but never fit it.
    try:
        name = registry.normalize_model_name(model or "random_forest")
        wrapper = registry.create_model(name, task)
        space = api._configure_search_space(wrapper, search_space, search_space_mode)
        if params is not None:
            if space is None:
                api._check_param_names(wrapper, params, "fixed")
            else:
                api._hold_fixed(wrapper, params, search_space)
        if metric is not None:
            wrapper.set_loss_function(metric, direction=metric_direction)
    except (ImportError, ValueError) as exc:
        return {**result, "request": {"supported": False, "reason": str(exc)}}
    return json_safe({**result, "request": {
        "supported": True,
        "model": name if model else None,
        "task": registry.normalize_task(task),
        "metric": wrapper._score_spec.name if metric is not None else None,
        "metric_direction": wrapper._score_spec.direction if metric is not None else None,
        "tuned_parameters": sorted(set(wrapper.param_search_space) - set(params or {}))
        if model and (params is None or space is not None) else [],
        "fixed_parameters": params or {},
    }})
