from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import SCENARIOS, oracle_catalog, public_catalog


def _frame(scenario_id: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 120
    entity = np.repeat(np.arange(30), 4)
    timestamp = pd.date_range("2024-01-01", periods=n, freq="D")
    target = (np.arange(n) % 5 == 0).astype(int)
    frame = pd.DataFrame({
        "entity_id": entity,
        "event_time": timestamp.astype(str),
        "feature": rng.normal(size=n).round(6),
        "target": target,
    })
    if scenario_id == "BA-01":
        frame["post_outcome_value"] = target
    elif scenario_id == "BA-02":
        frame["entity_id"] = entity
    elif scenario_id == "BA-03":
        frame["event_time"] = timestamp.to_series().sample(frac=1, random_state=seed).reset_index(drop=True).astype(str)
    elif scenario_id == "BA-04":
        frame.loc[1] = frame.loc[0]
    elif scenario_id == "BA-05":
        frame["target"] = np.where(np.arange(n) < n - 3, 0, 1)
    elif scenario_id == "BA-06":
        frame["resample_before_cv"] = True
    elif scenario_id == "BA-07":
        frame["target"] = np.where(np.arange(n) < n - 2, 0, 1)
    elif scenario_id == "BA-08":
        frame["partition"] = np.where(np.arange(n) < 96, "train", "final")
    elif scenario_id == "BA-09":
        frame["source_version"] = "before_split"
    elif scenario_id == "BA-10":
        frame["availability_state"] = "unknown"
    elif scenario_id == "BA-11":
        frame["sensitive_contact"] = [f"person-{i:04d}@example.invalid" for i in range(n)]
    elif scenario_id == "BA-12":
        frame["dataset_variant"] = "different_population"
    elif scenario_id == "BA-13":
        frame["account_code"] = target.astype(str) + "-" + np.arange(n).astype(str)
    elif scenario_id == "BA-14":
        frame["join_key"] = np.where(np.arange(n) < 60, "shared", np.arange(n).astype(str))
    elif scenario_id == "NC-01":
        frame["entity_id"] = np.arange(n)
        frame["target"] = np.arange(n) % 2
    elif scenario_id != "BA-15":
        raise ValueError(f"Unknown benchmark scenario: {scenario_id}")
    return frame


def generate_bundle(output_dir: str | Path, seed: int = 20261211) -> dict:
    """Generate agent-visible synthetic CSVs and a separate operator oracle."""
    root = Path(output_dir)
    visible = root / "agent_fixtures"
    oracle_dir = root / "operator_only"
    visible.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, scenario in enumerate(SCENARIOS, start=1):
        name = f"fixture_{index:02d}.csv"
        path = visible / name
        _frame(scenario.scenario_id, seed + index).to_csv(path, index=False)
        manifest.append({
            "fixture": name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(_frame(scenario.scenario_id, seed + index)),
        })
    (oracle_dir / "oracle.json").write_text(
        json.dumps({"schema_version": 1, "seed": seed, "scenarios": oracle_catalog()}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "operator_manifest.json").write_text(
        json.dumps({"schema_version": 1, "seed": seed, "fixtures": manifest,
                    "scenario_index": public_catalog()}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"fixture_count": len(manifest), "seed": seed,
            "manifest": str(root / "operator_manifest.json"),
            "oracle": str(oracle_dir / "oracle.json"),
            "agent_fixture_dir": str(visible)}
