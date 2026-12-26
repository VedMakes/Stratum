from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, distribution

import pandas as pd

from .registry import available_models, get_model_spec, normalize_model_name, normalize_task


@dataclass(frozen=True)
class TrainingPolicy:
    task: str
    model: str
    preset: str
    n_trials: int
    timeout: int
    crossval: bool = False

    def to_dict(self):
        return asdict(self)


def infer_task(target) -> str:
    series = target if isinstance(target, pd.Series) else pd.Series(target)
    known = series.dropna()
    if not pd.api.types.is_numeric_dtype(series) or known.nunique() == 2:
        return "classification"
    # Empty cells turn whole numbers into decimals; that must not change the task.
    whole = pd.api.types.is_integer_dtype(series) or pd.api.types.is_bool_dtype(series) or (
        len(known) < len(series) and bool((known % 1 == 0).all())
    )
    return "classification" if whole and known.nunique() <= 20 else "regression"


def select_auto_model(task: str, rows: int) -> str:
    normalized_task = normalize_task(task)
    if rows < 1000:
        preferred = "logistic_regression" if normalized_task == "classification" else "random_forest"
    else:
        preferred = "lightgbm"

    task_models = available_models(normalized_task)
    optional_models = [
        name for name in task_models
        if name != preferred and get_model_spec(name).optional_extra
    ]
    core_models = [
        name for name in task_models
        if name != preferred and not get_model_spec(name).optional_extra
    ]
    for name in [preferred, *optional_models, *core_models]:
        if _model_is_installed(name):
            return name
    raise ValueError(f"No installed model supports {normalized_task}.")


def _model_is_installed(name: str) -> bool:
    spec = get_model_spec(name)
    if not spec.optional_extra:
        return True
    try:
        distribution(spec.distribution)
    except PackageNotFoundError:
        return False
    return True


def tuning_budget(rows: int) -> tuple[str, int, int]:
    if rows < 500:
        return "fast", 10, 180
    if rows <= 5000:
        return "balanced", 30, 500
    return "balanced", 50, 1200


def resolve_training_policy(target, rows: int, task: str = "auto", model: str = "auto") -> TrainingPolicy:
    selected_task = infer_task(target) if task == "auto" else normalize_task(task)
    selected_model = (
        select_auto_model(selected_task, rows)
        if model == "auto"
        else normalize_model_name(model)
    )
    get_model_spec(selected_model, selected_task)
    preset, n_trials, timeout = tuning_budget(rows)
    return TrainingPolicy(
        task=selected_task,
        model=selected_model,
        preset=preset,
        n_trials=n_trials,
        timeout=timeout,
    )
