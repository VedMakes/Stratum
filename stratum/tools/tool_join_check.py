from __future__ import annotations

from pathlib import Path

from ..columns import is_number, name_words
from ..common import json_safe, load_csv, tool
from ..data.splitter import file_sha256, rowset_fingerprint
from ..session import require_session, save_artifact


@tool
def run_join_check(
    left_file: str,
    right_file: str,
    key: str,
    how: str = "left",
    target: str | None = None,
    output_file: str | None = None,
    sid: str | None = None,
) -> dict:
    if how not in {"left", "inner", "outer"}:
        return {"error": "how must be one of: left, inner, outer"}
    if bool(output_file) != bool(sid):
        return {"error": "output_file and sid must be supplied together to bind the join check."}
    left_path = Path(left_file).expanduser().resolve()
    right_path = Path(right_file).expanduser().resolve()
    left = load_csv(str(left_path))
    right = load_csv(str(right_path))
    if key not in left.columns or key not in right.columns:
        return {"error": f"Key '{key}' must exist in both CSVs."}
    if len(left) and len(right) and is_number(left[key]) != is_number(right[key]):
        return {"error": (
            f"Key '{key}' holds numbers in one file and text in the other, so no rows can match. "
            "Look for stray text in the number column, or write the key the same way in both files."
        )}

    output_path = None
    if output_file:
        output_path = Path(output_file).expanduser().resolve()
        session = require_session(sid)
        if Path(session["dataset_path"]).expanduser().resolve() != output_path:
            return {"error": "output_file must be the dataset path recorded for this session."}
        output = load_csv(str(output_path))
    else:
        output = None

    issues = []
    left_counts = left[key].value_counts(dropna=False)
    right_counts = right[key].value_counts(dropna=False)
    left_many = int((left_counts > 1).sum())
    right_many = int((right_counts > 1).sum())
    if left_many:
        issues.append({"issue_type": "left_key_not_unique", "severity": "medium", "duplicate_keys": left_many})
    if right_many:
        issues.append({"issue_type": "right_key_not_unique", "severity": "high", "duplicate_keys": right_many})

    counts_by_key = left_counts.to_frame("left").join(
        right_counts.to_frame("right"), how="left"
    ).fillna({"right": 0})
    estimated_inner_rows = int((counts_by_key["left"] * counts_by_key["right"]).sum())
    if how == "left":
        estimated_output_rows = int(
            (counts_by_key["left"] * counts_by_key["right"].clip(lower=1)).sum()
        )
        baseline = len(left)
    elif how == "outer":
        estimated_output_rows = (
            estimated_inner_rows
            + int((~left[key].isin(right[key])).sum())
            + int((~right[key].isin(left[key])).sum())
        )
        baseline = max(len(left), len(right))
    else:
        estimated_output_rows = estimated_inner_rows
        baseline = min(len(left), len(right))
    if baseline and estimated_output_rows / baseline > 1.5:
        issues.append({
            "issue_type": "join_row_explosion",
            "severity": "high",
            "estimated_output_rows": estimated_output_rows,
            "baseline_rows": baseline,
        })

    unmatched_left = int((~left[key].isin(right[key])).sum())
    unmatched_right = int((~right[key].isin(left[key])).sum())
    if unmatched_left:
        issues.append({
            "issue_type": "unmatched_left_rows",
            "severity": "medium",
            "count": unmatched_left,
        })
    if unmatched_right and how in {"inner", "outer"}:
        issues.append({
            "issue_type": "unmatched_right_rows",
            "severity": "medium",
            "count": unmatched_right,
        })

    if target:
        words = set(name_words(target))
        target_leak_columns = [
            str(col) for col in right.columns
            if col == target or (words and words <= set(name_words(col)))
        ]
        if target_leak_columns:
            issues.append({
                "issue_type": "right_table_target_leakage_risk",
                "severity": "high",
                "columns": target_leak_columns,
            })

    output_binding = None
    if output is not None and output_path is not None:
        expected_output = left.merge(right, on=key, how=how)
        expected_fingerprint = rowset_fingerprint(expected_output)
        observed_fingerprint = rowset_fingerprint(output)
        exact_match = expected_fingerprint == observed_fingerprint
        output_binding = {
            "status": "matched" if exact_match else "mismatch",
            "exact_match": exact_match,
            "output_path": str(output_path),
            "output_sha256": file_sha256(output_path),
            "expected_rows": len(expected_output),
            "observed_rows": len(output),
            "expected_rowset_fingerprint": expected_fingerprint,
            "observed_rowset_fingerprint": observed_fingerprint,
        }
        if not exact_match:
            issues.append({
                "issue_type": "join_output_mismatch",
                "severity": "high",
                "detail": "The supplied output CSV does not match the recomputed join row set and columns.",
            })

        save_artifact(
            sid,
            "join_check",
            str(output_path),
            metadata={
                "left_file": str(left_path),
                "left_sha256": file_sha256(left_path),
                "right_file": str(right_path),
                "right_sha256": file_sha256(right_path),
                "key": key,
                "how": how,
                "target": target,
                "output_binding": output_binding,
                "issues": issues,
                "verdict": "risky" if issues else "safe",
            },
        )

    return json_safe({
        "left_rows": len(left),
        "right_rows": len(right),
        "key": key,
        "how": how,
        "estimated_inner_rows": estimated_inner_rows,
        "estimated_output_rows": estimated_output_rows,
        "unmatched_left_rows": unmatched_left,
        "unmatched_right_rows": unmatched_right,
        "issues": issues,
        "verdict": "risky" if issues else "safe",
        "output_binding": output_binding,
    })
