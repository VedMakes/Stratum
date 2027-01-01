import math
from collections.abc import Mapping

from .registry import create_model, normalize_model_name, normalize_task
from .result import TrainingResult


PRESETS = {
    "fast": {
        "n_trials": 10,
        "timeout": 180,
        "crossval": False,
    },
    "balanced": {
        "n_trials": 30,
        "timeout": 500,
        "crossval": False,
    },
    "accurate": {
        "n_trials": 60,
        "timeout": 1200,
        "crossval": True,
    },
}


def _search_dimension(value, name):
    from skopt.space import Categorical, Integer, Real

    if isinstance(value, Integer):
        return value, {"type": "int", "low": int(value.low), "high": int(value.high)}
    if isinstance(value, Real):
        logarithmic = getattr(value, "prior", "") in {"log-uniform", "log"}
        return value, {
            "type": "float", "low": float(value.low), "high": float(value.high),
            "log": logarithmic,
        }
    if isinstance(value, Categorical):
        choices = list(value.categories)
        _validate_choices(choices, name)
        return value, {"type": "categorical", "choices": choices}
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Search-space parameter '{name}' must define an int, float, or categorical range."
        )

    kind = value.get("type")
    if kind == "int":
        if set(value) != {"type", "low", "high"}:
            raise ValueError(f"Integer search-space parameter '{name}' requires only type, low, and high.")
        low, high = value["low"], value["high"]
        if type(low) is not int or type(high) is not int or low >= high:
            raise ValueError(f"Integer search-space parameter '{name}' needs integer low < high.")
        return Integer(low, high), {"type": "int", "low": low, "high": high}
    if kind == "float":
        if set(value) - {"type", "low", "high", "log"} or not {"type", "low", "high"} <= set(value):
            raise ValueError(
                f"Float search-space parameter '{name}' requires type, low, high, and optional log."
            )
        low, high = value["low"], value["high"]
        logarithmic = value.get("log", False)
        if (
            isinstance(low, bool) or not isinstance(low, (int, float))
            or isinstance(high, bool) or not isinstance(high, (int, float))
            or not math.isfinite(low) or not math.isfinite(high) or low >= high
            or type(logarithmic) is not bool
        ):
            raise ValueError(f"Float search-space parameter '{name}' needs finite low < high and boolean log.")
        if logarithmic and low <= 0:
            raise ValueError(f"Log-scaled search-space parameter '{name}' needs low > 0.")
        normalized = {"type": "float", "low": float(low), "high": float(high), "log": logarithmic}
        prior = "log-uniform" if logarithmic else "uniform"
        return Real(low, high, prior=prior), normalized
    if kind == "categorical":
        if set(value) != {"type", "choices"} or not isinstance(value["choices"], list):
            raise ValueError(f"Categorical search-space parameter '{name}' requires type and a choices array.")
        choices = value["choices"]
        _validate_choices(choices, name)
        return Categorical(choices), {"type": "categorical", "choices": choices}
    raise ValueError(f"Search-space parameter '{name}' has unsupported type '{kind}'.")


def _validate_choices(choices, name):
    if len(choices) < 2 or any(
        isinstance(item, (dict, list))
        or not (item is None or isinstance(item, (str, bool, int, float)))
        or isinstance(item, float) and not math.isfinite(item)
        for item in choices
    ):
        raise ValueError(
            f"Categorical search-space parameter '{name}' needs at least two finite JSON scalar choices."
        )
    if any(item in choices[:index] for index, item in enumerate(choices)):
        raise ValueError(f"Categorical search-space parameter '{name}' has duplicate choices.")


def _check_param_names(wrapper, names, label):
    estimator = getattr(wrapper, "_model", None)
    if estimator is None or not hasattr(estimator, "get_params"):
        raise ValueError("The selected model does not expose tunable estimator parameters.")
    supported = wrapper._parameter_names()
    unknown = [name for name in names if not isinstance(name, str) or name not in supported]
    if unknown:
        raise ValueError(f"Unsupported {label} parameter(s) for this model: {unknown}.")


def _configure_search_space(wrapper, search_space, mode="replace"):
    if mode not in {"replace", "extend"}:
        raise ValueError("search_space_mode must be 'replace' or 'extend'.")
    if search_space is None:
        return None
    if not isinstance(search_space, Mapping) or not search_space:
        raise ValueError("search_space must be a non-empty mapping of model parameter names to ranges.")
    if len(search_space) > 30:
        raise ValueError("search_space may contain at most 30 parameters.")
    _check_param_names(wrapper, search_space, "search-space")

    dimensions = {}
    normalized = {}
    for name, value in search_space.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("search_space parameter names must be non-empty strings.")
        dimension, spec = _search_dimension(value, name)
        dimensions[name] = dimension
        normalized[name] = spec
    wrapper.param_search_space = (
        {**wrapper.param_search_space, **dimensions} if mode == "extend" else dimensions
    )
    return normalized


def _hold_fixed(wrapper, params, search_space):
    if not isinstance(params, Mapping):
        raise ValueError("params must be a mapping of model parameter names to values.")
    overlap = sorted(set(params) & set(search_space or {}))
    if overlap:
        raise ValueError(f"Parameters cannot be both fixed and searched: {overlap}.")
    _check_param_names(wrapper, params, "fixed")
    wrapper.param_search_space = {**wrapper.param_search_space, **params}


def train(
    task,
    model,
    X,
    y,
    *,
    tune=False,
    preset="balanced",
    metric=None,
    metric_direction=None,
    metric_response=None,
    params=None,
    search_space=None,
    search_space_mode="replace",
    n_trials=None,
    timeout=None,
    crossval=None,
    cv_splitter=None,
    cv_groups=None,
    fit_best=True,
    **model_kwargs,
):
    if search_space is not None and not tune:
        raise ValueError("search_space requires tune=True.")
    normalized_task = normalize_task(task)
    preset_config = _preset_config(preset) if tune else PRESETS["balanced"]

    if isinstance(model, str):
        model_name = normalize_model_name(model)
        if "crossval" not in model_kwargs and (tune or crossval is not None or cv_splitter is not None):
            model_kwargs["crossval"] = (
                True if cv_splitter is not None
                else preset_config["crossval"] if crossval is None else crossval
            )
        wrapper = create_model(model_name, normalized_task, **model_kwargs)
    else:
        model_name = model.__class__.__name__
        wrapper = model
        if tune and crossval is not None:
            wrapper.opt_crossval = crossval

    normalized_search_space = _configure_search_space(wrapper, search_space, search_space_mode)
    if params and tune:
        _hold_fixed(wrapper, params, search_space)
    elif params and isinstance(model, str):
        _check_param_names(wrapper, params, "fixed")

    if cv_splitter is not None:
        if not tune:
            raise ValueError("cv_splitter requires tune=True")
        wrapper.opt_crossval = True
        wrapper.cv = cv_splitter
        wrapper.cv_groups = cv_groups

    if metric is not None:
        wrapper.set_loss_function(metric, direction=metric_direction, response=metric_response)

    if tune:
        wrapper.optimize(
            X,
            y,
            n_trials=preset_config["n_trials"] if n_trials is None else n_trials,
            timeout=preset_config["timeout"] if timeout is None else timeout,
            fit_best=fit_best,
        )
    else:
        wrapper.fit(X, y, params=params)

    score_spec = getattr(wrapper, "_score_spec", None)
    return TrainingResult(
        model=wrapper,
        task=normalized_task,
        model_name=model_name,
        tuned=tune,
        preset=preset if tune else None,
        metric=metric,
        metadata={
            "n_trials": preset_config["n_trials"] if tune and n_trials is None else n_trials,
            "timeout": preset_config["timeout"] if tune and timeout is None else timeout,
            "crossval": getattr(wrapper, "opt_crossval", None),
            "metric_direction": getattr(score_spec, "direction", None),
            "metric_response": getattr(score_spec, "response", None),
            "search_space_source": "custom" if normalized_search_space is not None else "model_default",
            "search_space": normalized_search_space,
        },
    )


def _preset_config(preset):
    key = str(preset).strip().lower()
    try:
        return PRESETS[key]
    except KeyError as exc:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{preset}'. Valid presets: {valid}.") from exc
