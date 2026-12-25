from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
import uuid

from ..assurance import CandidateFreeze
from ..provenance import verify_run_artifact
from ..session import get_candidate_freeze, get_run, save_candidate_freeze
from .tool_operating_point import latest_operating_point


def _candidate_fingerprint(run: dict, artifact_sha256: str, operating_point: dict | None = None) -> str:
    selection = (run.get("training_policy") or {}).get("selection") or {}
    identity = {
        "artifact_sha256": artifact_sha256,
        "dataset_fingerprint": (run.get("provenance") or {}).get("dataset", {}).get("sha256"),
        "target_column": run.get("target_col"),
        "feature_names": list(run.get("feature_names") or []),
        "metric": selection.get("metric"),
        "metric_direction": selection.get("direction"),
        "best_params": run.get("best_params") or {},
    }
    if operating_point:  # Left out when unset so earlier freezes keep their fingerprint.
        identity["operating_point"] = operating_point
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def run_freeze_candidate(model_id: str, sid: str | None = None) -> dict:
    run = get_run(model_id)
    if not run:
        return {"error": f"Model '{model_id}' not found."}
    if sid and sid != run["sid"]:
        return {"error": f"Model '{model_id}' does not belong to session '{sid}'."}
    integrity = verify_run_artifact(run)
    if "error" in integrity:
        return {"error": integrity["error"]}
    policy = (run.get("training_policy") or {}).get("selection") or {}
    if not run.get("feature_names") or not policy.get("metric") or not policy.get("direction"):
        return {"error": "Cannot freeze a candidate without recorded features and a primary metric protocol."}
    provenance = run.get("provenance") or {}
    dataset_fingerprint = (provenance.get("dataset") or {}).get("sha256")
    artifact_sha256 = (provenance.get("artifact") or {}).get("sha256")
    if not dataset_fingerprint or not artifact_sha256:
        return {"error": "Candidate is missing verifiable dataset or artifact provenance."}
    operating_point = latest_operating_point(run)
    fingerprint = _candidate_fingerprint(run, artifact_sha256, operating_point)
    existing = get_candidate_freeze(model_id)
    if existing:
        if existing["candidate_fingerprint"] == fingerprint:
            return {"sid": run["sid"], **existing, "idempotent": True}
        return {"error": "Frozen candidate identity no longer matches the saved run and artifact."}
    assurance = (run.get("training_policy") or {}).get("assurance") or {}
    freeze = CandidateFreeze(
        freeze_id=f"freeze_{uuid.uuid4().hex[:12]}", sid=run["sid"], model_id=model_id,
        candidate_fingerprint=fingerprint, artifact_sha256=artifact_sha256,
        dataset_fingerprint=dataset_fingerprint, target_column=run["target_col"],
        feature_names=list(run["feature_names"]), metric=policy["metric"],
        metric_direction=policy["direction"], frozen_at=datetime.now(timezone.utc).isoformat(),
        experiment_id=assurance.get("experiment_id"), spec_version=assurance.get("spec_version"),
        operating_point=operating_point,
    )
    save_candidate_freeze(freeze)
    return {"sid": run["sid"], **freeze.__dict__, "status": "frozen", "idempotent": False}
