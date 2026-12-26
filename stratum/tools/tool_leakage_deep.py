from __future__ import annotations

from ..audit import conflicting_labels, sounds_post_outcome
from ..columns import as_text
from ..common import json_safe, load_csv, tool
from ..data.profiler import category_strength, detect_datetime_columns, profile_target_relationship
from ..session import create_decision, ensure_session


@tool
def run_leakage_deep(
    file: str, target: str, time_col: str | None = None, sid: str | None = None,
    features: list[str] | None = None, confirmed_features: list[str] | None = None,
) -> dict:
    df = load_csv(file, target)
    sid = ensure_session(sid, file, target)
    if features is not None:
        invalid = sorted(set(features) - (set(df.columns) - {target}))
        if invalid:
            return {"error": f"Requested leakage features are absent or equal the target: {invalid}"}
        df = df[list(dict.fromkeys(features)) + [target]]
    confirmed_features = set(confirmed_features or [])
    y = df[target]
    flags = []

    for col in df.columns:
        if col == target:
            continue
        same = as_text(df[col]).equals(as_text(y))
        if same:
            flags.append({
                "flag_type": "duplicate_target",
                "severity": "critical",
                "column": str(col),
                "reasoning": "Column values exactly duplicate the target.",
                "recommendation": "drop",
            })

    for item in profile_target_relationship(df, target):
        stat = item.get("abs_statistic") or 0.0
        if stat >= .95:
            flags.append({
                "flag_type": "near_perfect_target_relationship",
                "severity": "critical",
                "column": item["column"],
                "method": item["method"],
                "statistic": stat,
                "recommendation": "drop_or_investigate_lineage",
            })

    datetime_cols = detect_datetime_columns(df)
    for col in df.select_dtypes(exclude=["number", "bool"]).columns:
        # One row per date always "matches" the target; dates get their own question below.
        if col == target or str(col) in datetime_cols:
            continue
        n_unique = df[col].nunique(dropna=True)
        if 20 < n_unique <= max(2000, len(df) // 2):
            stat, method = category_strength(df[col], y)
            if stat >= .95:
                flags.append({
                    "flag_type": "high_cardinality_target_encoding_smell",
                    "severity": "high",
                    "column": str(col),
                    "method": method,
                    "statistic": round(stat, 6),
                    "reasoning": "High-cardinality categorical column is almost perfectly associated with the target.",
                })

    def ask_if_available(flag: dict, question: str, why: str) -> None:
        """Flag a column that may be recorded after the outcome, and ask unless the user already confirmed it."""
        if flag["column"] in confirmed_features:
            flag["availability_confirmed_by_spec"] = True
        else:
            flag["decision_id"] = create_decision(
                sid, "temporal_availability", question, why,
                column=flag["column"],
                options=["available_before_prediction", "post_outcome", "unknown"],
                safe_answers=["available_before_prediction"],
                recommended="unknown",
                blocking=True,
                source="stratum_leakage_deep",
            )
            flag["reasoning"] += " Availability still needs user confirmation."
        flags.append(flag)

    for col in df.columns:
        if col != target and sounds_post_outcome(col):
            ask_if_available({
                "flag_type": "post_outcome_name_signal", "severity": "medium", "column": str(col),
                "reasoning": "Column name suggests data that may be recorded after the outcome.",
            }, f"Was column '{col}' available before prediction time?",
                "If this column is recorded after the outcome, it can leak the target.")

    conflicts = conflicting_labels(df, target)
    if conflicts:
        flags.append({"flag_type": "conflicting_labels_for_duplicate_features", **conflicts})

    for col in datetime_cols:
        if col not in {target, time_col}:
            ask_if_available({
                "flag_type": "temporal_feature_requires_lineage_check", "severity": "medium", "column": col,
                "reasoning": "Datetime-like feature should be confirmed as available before prediction time.",
            }, f"Was datetime column '{col}' known before prediction time?",
                "Datetime-like features are safe only if they are available at scoring time.")

    flags.sort(key=lambda item: {"critical": 3, "high": 2, "medium": 1}.get(item["severity"], 0), reverse=True)
    return json_safe({
        "rows": len(df),
        "sid": sid,
        "target": target,
        "flags": flags,
        "verdict": "critical" if any(f["severity"] == "critical" for f in flags) else (
            "risky" if flags else "clean"
        ),
    })
