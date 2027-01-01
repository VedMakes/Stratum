"""The rows a run trains on and the time-ordered folds it uses, shared by every tool that repeats them."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, train_test_split

from ..columns import parse_times
from ..common import Stop, load_csv
from ..data.splitter import file_sha256
from ..session import get_artifacts


class _TimestampGroupedTimeSeriesSplit:
    """Walk-forward CV over unique ordered time values, keeping ties together."""

    def __init__(self, ordered_times: pd.Series, n_splits: int, gap_periods: int):
        self._ordered_times = ordered_times.reset_index(drop=True)
        self.n_splits = n_splits
        self.gap_periods = gap_periods
        self._unique_times = self._ordered_times.drop_duplicates().reset_index(drop=True)
        if len(self._unique_times) <= n_splits:
            raise ValueError(
                f"Time-series validation needs more than {n_splits} unique training periods; "
                f"found {len(self._unique_times)}."
            )
        self._splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap_periods)
        self._folds = list(self._splitter.split(np.arange(len(self._unique_times))))
        self._period_codes = pd.factorize(self._ordered_times, sort=True)[0]

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if len(X) != len(self._period_codes):
            raise ValueError("Time-series splitter row count does not match training data.")
        for train_periods, valid_periods in self._folds:
            train_rows = np.flatnonzero(np.isin(self._period_codes, train_periods))
            valid_rows = np.flatnonzero(np.isin(self._period_codes, valid_periods))
            if not len(train_rows) or not len(valid_rows):
                raise ValueError("Time-series validation produced an empty training or validation fold.")
            yield train_rows, valid_rows


def _ordered_time_values(values: pd.Series, column: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"Validation time column '{column}' contains null values.")
    if pd.api.types.is_bool_dtype(values.dtype) or values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).any():
        raise ValueError(f"Validation time column '{column}' cannot contain boolean values.")
    if pd.api.types.is_numeric_dtype(values.dtype):
        parsed = pd.to_numeric(values, errors="coerce")
        failures = ~np.isfinite(parsed.to_numpy(dtype=float))
    else:
        parsed = parse_times(values)
        failures = parsed.isna().to_numpy()
    if failures.any():
        raise ValueError(
            f"Validation time column '{column}' contains {int(failures.sum())} invalid values."
        )
    return parsed.reset_index(drop=True)


def walk_forward(df: pd.DataFrame, time_column: str, n_splits: int, gap_periods: int = 0):
    """Walk-forward folds over a time column, and the row order they expect."""
    times = _ordered_time_values(df[time_column], time_column)
    order = np.argsort(times.to_numpy(), kind="stable")
    return _TimestampGroupedTimeSeriesSplit(times.iloc[order], n_splits, gap_periods), order


def repeatable_split(df: pd.DataFrame, target: str, parameters: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The split a run gets when it chose none; the same parameters always give the same rows."""
    frame = df[[col for col in df.columns if col != target] + [target]]
    return train_test_split(
        frame, test_size=parameters["test_size"], random_state=parameters["seed"],
        stratify=frame[target] if parameters["stratify"] else None,
    )


def _find_split_manifest(sid: str, split_id: str) -> dict | None:
    for artifact in get_artifacts(sid, kind="split_manifest"):
        manifest = artifact.get("metadata") or {}
        if manifest.get("split_id") == split_id:
            return manifest
    return None


def split_problem(manifest: dict | None, source_sha256: str) -> str | None:
    """Why a saved split can no longer be trusted, or None."""
    if manifest is None:
        return "The saved split manifest is unavailable."
    if manifest.get("source_sha256") != source_sha256:
        return "Source CSV changed after the split was created; create a new split."
    try:
        for part, name in (("train", "training"), ("test", "test")):
            if file_sha256(manifest[f"{part}_path"]) != manifest.get(f"{part}_sha256"):
                return f"Saved {name} split changed after creation; create a new split."
    except (KeyError, OSError) as exc:
        return f"Saved split files are unavailable: {exc}"
    return None


def _load_saved_split(file: str, target: str, sid: str, split_id: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    manifest = _find_split_manifest(sid, split_id)
    if not manifest:
        raise Stop(f"Split '{split_id}' was not found in session '{sid}'.")
    if manifest.get("target") != target:
        raise Stop(f"Split '{split_id}' was created for a different target.")
    problem = split_problem(manifest, file_sha256(file))
    if problem:
        raise Stop(problem)
    frames = []
    for part, name in (("train", "training"), ("test", "test")):
        try:
            frames.append(load_csv(manifest[f"{part}_path"], target))
        except Stop as stop:
            raise Stop(f"Unable to load saved {name} split: {stop}") from stop
    train_df, test_df = frames
    train_features, test_features = (
        [name for name in frame.columns if name not in (target, manifest.get("excluded_feature"))] for frame in frames
    )
    if train_features != test_features:
        raise Stop("Saved train and test splits have different feature schemas.")
    if not train_features:
        raise Stop("Saved split has no usable model features.")
    if train_df[target].isna().any() or test_df[target].isna().any():
        raise Stop("Training and test splits must not contain null target values.")
    return train_df, test_df, manifest
