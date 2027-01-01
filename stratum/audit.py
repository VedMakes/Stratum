from __future__ import annotations

import pandas as pd

from .columns import id_evidence, name_words
from .data.profiler import detect_datetime_columns, profile_target_relationship
from .ml.policy import infer_task as infer_model_task

LEAK_WORDS = {
    "date", "datetime", "time", "timestamp", "paid", "received", "completed", "final", "result", "results",
    "outcome", "after", "post", "end",
}


def sounds_post_outcome(name: str) -> bool:
    """Whole words only, so postcode and lifetime_value are not suspected."""
    return not LEAK_WORDS.isdisjoint(name_words(name))


def infer_task(target: pd.Series) -> str:
    if infer_model_task(target) == "regression":
        return "regression"
    return "binary" if target.nunique(dropna=True) == 2 else "multiclass"


def _encoded_target(target: pd.Series) -> pd.Series | None:
    clean = target.dropna()
    if clean.nunique() == 2:
        mapping = {value: i for i, value in enumerate(clean.unique())}
        return target.map(mapping).astype(float)
    if pd.api.types.is_numeric_dtype(target):
        return pd.to_numeric(target, errors="coerce")
    return None


def inspect_dataframe(df: pd.DataFrame, target: str) -> tuple[list[dict], dict]:
    y = df[target]
    task = infer_task(y)
    y_numeric = _encoded_target(y)
    target_relationships = {
        item["column"]: item
        for item in profile_target_relationship(df, target)
        if item["abs_statistic"] is not None
    }
    datetime_columns = set(detect_datetime_columns(df))
    flags = []
    for col in df.columns:
        if col == target:
            continue
        series = df[col]
        relationship = target_relationships.get(str(col), {})
        correlation = float(relationship.get("abs_statistic") or 0.0)
        threshold = .95 if task == "regression" else .85
        medium = .70
        name_signal = sounds_post_outcome(col)
        if correlation > threshold or (task != "regression" and correlation >= medium) or (
            name_signal and correlation > .5
        ):
            confidence = min(1.0, correlation + (.1 if name_signal else 0))
            flags.append({
                "flag_type": "leakage", "column": str(col), "confidence": confidence,
                "reasoning": f"Absolute target correlation is {correlation:.3f}"
                + (" and the column name suggests post-outcome data." if name_signal else "."),
                "recommendation": "drop" if confidence >= .85 else "investigate",
            })
        identifier = None if str(col) in datetime_columns else id_evidence(str(col), series)
        if identifier:
            confidence, reasoning = identifier
            flags.append({
                "flag_type": "id_col", "column": str(col), "confidence": confidence, "reasoning": reasoning,
                "recommendation": "drop" if confidence >= .95 else "investigate",
            })
        null_rate = float(series.isna().mean())
        null_corr = 0.0
        if y_numeric is not None and 0 < null_rate < 1:
            null_corr = abs(float(pd.Series(series.isna().astype(float)).corr(y_numeric) or 0))
        if null_rate > .2 or null_corr > .15:
            predictive = null_corr > .15
            flags.append({
                "flag_type": "null_pattern", "column": str(col),
                "confidence": min(1.0, max(null_rate, null_corr + .4)),
                "reasoning": (
                    f"{null_rate:.1%} nulls; null presence correlates {null_corr:.3f} with target. "
                    "Nulls may be predictive; keep an indicator."
                    if predictive else f"{null_rate:.1%} nulls; nulls appear to be noise."
                ),
                "recommendation": "keep_with_caution" if predictive else "investigate",
            })
    if task in {"binary", "multiclass"}:
        counts = y.value_counts(normalize=True)
        if len(counts) > 1 and counts.min() < .15:
            ratio = counts.max() / counts.min()
            flags.append({
                "flag_type": "imbalance", "column": target,
                "confidence": min(1.0, 1 - float(counts.min())),
                "reasoning": f"Minority class is {counts.min():.1%}; imbalance ratio is {ratio:.2f}:1.",
                "recommendation": "investigate",
            })
    for col in sorted(datetime_columns):
        if col == target:
            continue
        flags.append({
            "flag_type": "temporal", "column": str(col), "confidence": .8,
            "reasoning": "Datetime column detected; random splitting may leak future information.",
            "recommendation": "investigate",
        })
    balance = (
        {str(k): int(v) for k, v in y.value_counts(dropna=False).items()}
        if task != "regression" else None
    )
    stats = {
        "rows": len(df), "cols": len(df.columns), "target_type": task,
        "class_balance": balance,
        "null_counts": {str(k): int(v) for k, v in df.isna().sum().items()},
        "datetime_columns": sorted(datetime_columns),
    }
    return flags, stats


def conflicting_labels(df: pd.DataFrame, target: str) -> dict | None:
    """How often identical feature values carry different labels, or None."""
    features = [col for col in df.columns if col != target]
    if not features:
        return None
    grouped = df.groupby(features, dropna=False, sort=False)[target]
    labels = grouped.nunique(dropna=True)
    conflicts = labels[labels > 1]
    if conflicts.empty:
        return None
    return {
        "severity": "medium",
        "count": int(len(conflicts)),
        "affected_rows": int(grouped.size().reindex(conflicts.index).sum()),
        "reasoning": (
            "Identical observed feature values map to multiple labels. This can be "
            "normal outcome uncertainty; review row identity and label provenance "
            "before treating it as a data error."
        ),
    }
