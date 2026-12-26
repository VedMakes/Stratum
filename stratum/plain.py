"""The plain core of a training result (verdict, why, what next) shared by the terminal, reports and agents."""
from __future__ import annotations

FEW_TEST_ROWS = 30
# Scores that are shares of rows, so chance alone moves them by up to about 1 / sqrt(test rows).
SHARE_METRICS = ("accuracy", "f1", "precision", "recall", "roc_auc")

METRIC_WORDS = {
    "accuracy": "share of rows it gets right",
    "balanced_accuracy": "average share it gets right in each class; guessing gives 1 / number of classes",
    "roc_auc": "how well it ranks yes above no; 0.5 is guessing",
    "f1_weighted": "balance of catching cases and avoiding false alarms",
    "r2": "1 is perfect, 0 is guessing the average",
    "rmse": "typical miss in the target's own units, counting big misses more",
    "mae": "average miss in the target's own units",
}


def training_summary(run: dict) -> dict:
    """`run` is a training result or a saved run; both carry evaluation, split_metadata and top_features."""
    evaluation = run.get("evaluation") or {}
    comparison = evaluation.get("comparison") or {}
    test_rows = (run.get("split_metadata") or {}).get("test_rows")
    small = test_rows is not None and test_rows < FEW_TEST_ROWS
    beats = comparison.get("model_beats_baseline") if "model_score" in comparison else None
    close = bool(beats and test_rows and any(name in comparison["metric"] for name in SHARE_METRICS)
                 and comparison["model_score"] - comparison["baseline_score"] < test_rows ** -.5)
    why = []
    if test_rows is not None:
        why.append(f"Tested on {test_rows:,} rows the model did not train on.")
    if beats is None:
        verdict = "Not assessed: " + comparison.get("reason", "this run has no comparison with a simple guess.")
    else:
        verdict = (
            "NOT better than guessing." if not beats
            else "Looks better than guessing, but there are too few test rows to be sure." if small
            else "Only slightly better than guessing, which could be luck." if close
            else "Better than guessing."
        )
        # Runs saved by older versions did not record a direction.
        better = {"maximize": "higher is better", "minimize": "lower is better"}.get(comparison.get("direction"))
        notes = "; ".join(filter(None, (METRIC_WORDS.get(comparison["metric"]), better)))
        why.append(
            f"{comparison['metric']}{f' ({notes})' if notes else ''}: model {comparison['model_score']:.3f}, "
            f"simple guess {comparison['baseline_score']:.3f}."
        )
    top = [str(item["name"]) for item in (run.get("top_features") or [])[:3]]
    if top:
        why.append("Relies most on: " + ", ".join(top) + ".")
    if beats and not close:
        next_steps = ["Check it on labeled rows it has never seen before you rely on it."]
    else:
        next_steps = [
            "Do not use this model's predictions yet.",
            "Try another model, or add columns that are known in advance and relate to the outcome.",
        ]
    if small:
        next_steps.append(f"Collect more rows: {test_rows} test rows cannot settle it either way.")
    return {"verdict": verdict, "beats_guessing": beats and not close, "why": why,
            "warnings": evaluation.get("warnings") or [], "next": next_steps}
