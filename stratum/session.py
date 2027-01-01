from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import Stop, json_safe, stratum_home
from .assurance import (
    AssuranceAssessment, AssuranceInvalidation, CandidateFreeze, EvaluationUse,
    EvidenceRef, ExperimentSpec, Finding, ProviderExecution, ProviderHealth,
)


CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS sessions (
    sid TEXT PRIMARY KEY, created_at TEXT, dataset_path TEXT,
    target_col TEXT, goal TEXT
);"""
CREATE_FLAGS = """
CREATE TABLE IF NOT EXISTS flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sid TEXT, flag_id TEXT UNIQUE,
    flag_type TEXT, column_name TEXT, confidence REAL, reasoning TEXT,
    status TEXT DEFAULT 'pending', user_comment TEXT, created_at TEXT,
    resolved_at TEXT
);"""
CREATE_RUNS = """
CREATE TABLE IF NOT EXISTS runs (
    model_id TEXT PRIMARY KEY, sid TEXT, model_name TEXT, task TEXT,
    best_params TEXT, metrics TEXT, top_features TEXT,
    decision_tree_summary TEXT, optuna_top5 TEXT, created_at TEXT,
    dataset_path TEXT, target_col TEXT, feature_names TEXT,
    feature_dtypes TEXT, preprocessing TEXT, metric_direction TEXT,
    artifact_path TEXT, training_policy TEXT, split_metadata TEXT, evaluation TEXT,
    provenance TEXT, tracking TEXT
);"""
CREATE_ARTIFACTS = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY, sid TEXT, model_id TEXT, kind TEXT,
    path TEXT, metadata TEXT, created_at TEXT
);"""
CREATE_DECISIONS = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sid TEXT, decision_id TEXT UNIQUE,
    decision_type TEXT, column_name TEXT, question TEXT, why_it_matters TEXT,
    options TEXT, safe_answers TEXT DEFAULT '[]', recommended TEXT, blocking INTEGER DEFAULT 0,
    status TEXT DEFAULT 'pending', answer TEXT, user_comment TEXT,
    source TEXT, created_at TEXT, resolved_at TEXT
);"""
CREATE_JOURNAL = """
CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sid TEXT, event_id TEXT UNIQUE,
    actor TEXT, event_type TEXT, summary TEXT, payload TEXT, created_at TEXT
);"""
CREATE_EXPERIMENT_SPECS = """
CREATE TABLE IF NOT EXISTS experiment_specs (
    experiment_id TEXT NOT NULL, sid TEXT NOT NULL, version INTEGER NOT NULL,
    schema_version INTEGER NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, version)
);"""
CREATE_ASSESSMENTS = """
CREATE TABLE IF NOT EXISTS assurance_assessments (
    assessment_id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, spec_version INTEGER NOT NULL,
    sid TEXT NOT NULL, schema_version INTEGER NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
);"""
CREATE_INVALIDATIONS = """
CREATE TABLE IF NOT EXISTS assurance_invalidations (
    invalidation_id TEXT PRIMARY KEY, sid TEXT NOT NULL, assessment_id TEXT NOT NULL,
    experiment_id TEXT NOT NULL, spec_version INTEGER NOT NULL,
    schema_version INTEGER NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
);"""
CREATE_EVIDENCE = """
CREATE TABLE IF NOT EXISTS assurance_evidence (
    evidence_id TEXT PRIMARY KEY, sid TEXT NOT NULL, schema_version INTEGER NOT NULL,
    payload TEXT NOT NULL, created_at TEXT NOT NULL
);"""
CREATE_FINDINGS = """
CREATE TABLE IF NOT EXISTS assurance_findings (
    finding_id TEXT PRIMARY KEY, assessment_id TEXT NOT NULL, experiment_id TEXT NOT NULL,
    spec_version INTEGER NOT NULL, sid TEXT NOT NULL, schema_version INTEGER NOT NULL,
    payload TEXT NOT NULL, created_at TEXT NOT NULL
);"""
CREATE_PROVIDER_EXECUTIONS = """
CREATE TABLE IF NOT EXISTS provider_executions (
    execution_id TEXT PRIMARY KEY, assessment_id TEXT NOT NULL, experiment_id TEXT NOT NULL,
    spec_version INTEGER NOT NULL, sid TEXT NOT NULL, schema_version INTEGER NOT NULL,
    payload TEXT NOT NULL, created_at TEXT NOT NULL
);"""
CREATE_PROVIDER_HEALTH = """
CREATE TABLE IF NOT EXISTS provider_health (
    id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT NOT NULL,
    schema_version INTEGER NOT NULL, payload TEXT NOT NULL, checked_at TEXT NOT NULL
);"""
CREATE_EVALUATION_USES = """
CREATE TABLE IF NOT EXISTS evaluation_uses (
    use_id TEXT PRIMARY KEY, sid TEXT NOT NULL, model_id TEXT NOT NULL,
    dataset_fingerprint TEXT NOT NULL, evaluation_fingerprint TEXT NOT NULL,
    purpose TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);"""
CREATE_DAY_FIRST = """
CREATE TABLE IF NOT EXISTS day_first (
    file TEXT NOT NULL, column_name TEXT NOT NULL, PRIMARY KEY (file, column_name)
);"""

CREATE_CANDIDATE_FREEZES = """
CREATE TABLE IF NOT EXISTS candidate_freezes (
    model_id TEXT PRIMARY KEY, freeze_id TEXT NOT NULL UNIQUE, sid TEXT NOT NULL,
    candidate_fingerprint TEXT NOT NULL, payload TEXT NOT NULL, frozen_at TEXT NOT NULL
);"""

RUN_COLUMNS = {
    "dataset_path": "TEXT",
    "target_col": "TEXT",
    "feature_names": "TEXT",
    "feature_dtypes": "TEXT",
    "preprocessing": "TEXT",
    "metric_direction": "TEXT",
    "artifact_path": "TEXT",
    "training_policy": "TEXT",
    "split_metadata": "TEXT",
    "evaluation": "TEXT",
    "provenance": "TEXT",
    "tracking": "TEXT",
}
UNSAFE_DECISION_ANSWERS = {"unknown", "deferred", "reject", "rejected"}
NON_ASSURANCE_DECISION_TYPES = {"deployment_authorization"}


def _answer_is_safe(answer: str | None, safe_answers: list[str]) -> bool:
    if answer is None or answer not in safe_answers:
        return False
    return answer.strip().casefold() not in UNSAFE_DECISION_ANSWERS


def _resolution_state(status: str, answer: str | None, safe_answers: list[str]) -> str:
    if status != "resolved":
        return "pending" if status == "pending" else "invalidated"
    if _answer_is_safe(answer, safe_answers):
        return "confirmed"
    normalized = (answer or "").strip().casefold()
    if normalized in {"unknown", "deferred"}:
        return normalized
    if normalized in {"reject", "rejected"}:
        return "rejected"
    return "unsafe"


def _decision_changes_assurance_scope(decision_type: str) -> bool:
    # Deployment authorization governs a later operational action, not the
    # validity of the dataset, protocol, or already-run evaluation.
    return decision_type not in NON_ASSURANCE_DECISION_TYPES


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db_path(db_path: str | Path | None = None) -> Path:
    configured = db_path or os.environ.get("STRATUM_DB_PATH")
    return Path(configured).expanduser() if configured else stratum_home() / "sessions.db"


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    timeout_value = os.environ.get("STRATUM_SQLITE_BUSY_TIMEOUT_MS", "15000")
    try:
        busy_timeout_ms = int(timeout_value)
    except ValueError as exc:
        raise ValueError("STRATUM_SQLITE_BUSY_TIMEOUT_MS must be a non-negative integer") from exc
    if busy_timeout_ms < 0:
        raise ValueError("STRATUM_SQLITE_BUSY_TIMEOUT_MS must be a non-negative integer")
    conn = sqlite3.connect(path, timeout=busy_timeout_ms / 1000)
    conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
    if os.name == "posix":
        try:
            path.chmod(0o600)
        except OSError:
            conn.close()
            raise
    conn.row_factory = sqlite3.Row
    _initialize(conn)
    return conn


# Raise this whenever _initialize gains a table or column.
SCHEMA_VERSION = 2


def _initialize(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        conn.close()
        raise RuntimeError(
            f"The Stratum database uses schema version {version}, newer than this release supports "
            f"({SCHEMA_VERSION}). Upgrade Stratum, or set STRATUM_HOME to a different folder."
        )
    if version == SCHEMA_VERSION:
        return
    for statement in (
        CREATE_SESSIONS, CREATE_FLAGS, CREATE_RUNS, CREATE_ARTIFACTS,
        CREATE_DECISIONS, CREATE_JOURNAL, CREATE_EXPERIMENT_SPECS,
        CREATE_ASSESSMENTS, CREATE_INVALIDATIONS, CREATE_EVIDENCE, CREATE_FINDINGS,
        CREATE_PROVIDER_EXECUTIONS, CREATE_PROVIDER_HEALTH,
        CREATE_EVALUATION_USES, CREATE_CANDIDATE_FREEZES, CREATE_DAY_FIRST,
    ):
        conn.execute(statement)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    for name, sql_type in RUN_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {sql_type}")
    decision_columns = {row[1] for row in conn.execute("PRAGMA table_info(decisions)")}
    if "safe_answers" not in decision_columns:
        conn.execute("ALTER TABLE decisions ADD COLUMN safe_answers TEXT DEFAULT '[]'")
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    conn.commit()


def _record_payload(record: Any, expected_type: type) -> dict:
    if not isinstance(record, expected_type):
        raise TypeError(f"record must be {expected_type.__name__}")
    record.validate()
    return json_safe(record.__dict__)


def _record_rows(table: str, sid: str, db_path: str | Path | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(f"SELECT payload FROM {table} WHERE sid=? ORDER BY created_at", (sid,)).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def _invalidate_assessment_rows(
    conn: sqlite3.Connection, sid: str, *, trigger: str, reason: str,
    experiment_id: str | None = None, older_than_spec_version: int | None = None,
    changed_data_fingerprint: str | None = None, split_id: str | None = None,
    policy_version: str | None = None,
) -> list[dict]:
    rows = conn.execute(
        "SELECT assessment_id, experiment_id, spec_version, payload FROM assurance_assessments "
        "WHERE sid=? ORDER BY created_at", (sid,),
    ).fetchall()
    invalidated = []
    for row in rows:
        payload = json.loads(row["payload"])
        if payload["status"] == "stale":
            continue
        if experiment_id and row["experiment_id"] != experiment_id:
            continue
        if split_id and payload.get("split_id") != split_id:
            continue
        if policy_version and payload.get("policy_version") == policy_version:
            continue
        if older_than_spec_version is not None and row["spec_version"] >= older_than_spec_version:
            continue
        if changed_data_fingerprint and payload.get("data_fingerprint") == changed_data_fingerprint:
            continue
        previous_status = payload["status"]
        payload["status"] = "stale"
        conn.execute(
            "UPDATE assurance_assessments SET payload=? WHERE assessment_id=? AND sid=?",
            (json.dumps(json_safe(payload)), row["assessment_id"], sid),
        )
        invalidation = AssuranceInvalidation(
            invalidation_id=f"invalidation_{uuid.uuid4().hex[:12]}", sid=sid,
            assessment_id=row["assessment_id"], experiment_id=row["experiment_id"],
            spec_version=row["spec_version"], trigger=trigger, reason=reason,
            previous_status=previous_status,
            scope={
                "data_fingerprint": payload.get("data_fingerprint"),
                "split_id": payload.get("split_id"),
                "policy_version": payload.get("policy_version"),
            }, created_at=_now(),
        )
        invalidation_payload = _record_payload(invalidation, AssuranceInvalidation)
        conn.execute(
            "INSERT INTO assurance_invalidations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (invalidation.invalidation_id, sid, invalidation.assessment_id,
             invalidation.experiment_id, invalidation.spec_version,
             invalidation.schema_version, json.dumps(invalidation_payload),
             invalidation.created_at),
        )
        invalidated.append(invalidation_payload)
    return invalidated


def invalidate_assessments(
    sid: str, *, trigger: str, reason: str, experiment_id: str | None = None,
    changed_data_fingerprint: str | None = None,
    split_id: str | None = None,
    policy_version: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict]:
    """Supersede evidence after a detected change without deleting its history."""
    with _connect(db_path) as conn:
        return _invalidate_assessment_rows(
            conn, sid, trigger=trigger, reason=reason, experiment_id=experiment_id,
            changed_data_fingerprint=changed_data_fingerprint, split_id=split_id,
            policy_version=policy_version,
        )


def retire_old_policy(sid: str, policy_version: str) -> list[dict]:
    """Supersede assessments made under an earlier assurance policy."""
    return invalidate_assessments(
        sid, trigger="assurance_policy_updated",
        reason=f"Assurance policy version changed to {policy_version}.", policy_version=policy_version,
    )


def save_experiment_spec(spec: ExperimentSpec, db_path: str | Path | None = None) -> None:
    payload = _record_payload(spec, ExperimentSpec)
    with _connect(db_path) as conn:
        if not conn.execute("SELECT 1 FROM sessions WHERE sid=?", (spec.sid,)).fetchone():
            raise ValueError(f"Session '{spec.sid}' not found")
        latest = conn.execute(
            "SELECT MAX(version) FROM experiment_specs WHERE experiment_id=?", (spec.experiment_id,)
        ).fetchone()[0]
        if latest is not None and spec.version != latest + 1:
            raise ValueError(f"Spec version must increment from {latest} to {latest + 1}")
        if latest is None and spec.version != 1:
            raise ValueError("First experiment spec version must be 1")
        conn.execute(
            "INSERT INTO experiment_specs VALUES (?, ?, ?, ?, ?, ?)",
            (spec.experiment_id, spec.sid, spec.version, spec.schema_version,
             json.dumps(payload), _now()),
        )
        if latest is not None:
            _invalidate_assessment_rows(
                conn, spec.sid, trigger="experiment_spec_updated",
                reason=f"Experiment specification advanced to version {spec.version}.",
                experiment_id=spec.experiment_id,
                older_than_spec_version=spec.version,
            )


def current_spec(sid: str, experiment_id: str | None = None) -> dict:
    """The latest version of an experiment; the ID may be left out when the session has only one."""
    specs = get_experiment_specs(sid)
    if not specs:
        raise Stop("No assurance plan exists for this session.")
    known = {item["experiment_id"] for item in specs}
    if experiment_id is None:
        if len(known) != 1:
            raise Stop("Pass experiment_id because this session has multiple assurance experiments.")
        experiment_id = next(iter(known))
    if experiment_id not in known:
        raise Stop(f"Experiment '{experiment_id}' was not found in this session.")
    return max((item for item in specs if item["experiment_id"] == experiment_id), key=lambda item: item["version"])


def get_experiment_specs(sid: str, db_path: str | Path | None = None) -> list[dict]:
    return _record_rows("experiment_specs", sid, db_path)


def save_assessment(assessment: AssuranceAssessment, db_path: str | Path | None = None) -> None:
    payload = _record_payload(assessment, AssuranceAssessment)
    with _connect(db_path) as conn:
        spec = conn.execute(
            "SELECT sid, payload FROM experiment_specs WHERE experiment_id=? AND version=?",
            (assessment.experiment_id, assessment.spec_version),
        ).fetchone()
        if not spec or spec["sid"] != assessment.sid:
            raise ValueError("Assessment must reference a saved spec version in the same session")
        spec_payload = json.loads(spec["payload"])
        if assessment.data_fingerprint != spec_payload["dataset_fingerprint"]:
            raise ValueError("Assessment data_fingerprint must match its saved experiment spec")
        conn.execute(
            "INSERT INTO assurance_assessments VALUES (?, ?, ?, ?, ?, ?, ?)",
            (assessment.assessment_id, assessment.experiment_id, assessment.spec_version,
             assessment.sid, assessment.schema_version, json.dumps(payload), _now()),
        )


def finalize_assessment(
    sid: str, assessment_id: str, status: str, db_path: str | Path | None = None,
) -> None:
    if status not in {"ready_for_training", "blocked", "failed", "stale"}:
        raise ValueError("final status must be ready_for_training, blocked, failed, or stale")
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload FROM assurance_assessments WHERE assessment_id=? AND sid=?",
            (assessment_id, sid),
        ).fetchone()
        if not row:
            raise ValueError("Assessment was not found in this session")
        payload = json.loads(row["payload"])
        if payload["status"] != "running":
            raise ValueError("Only a running assessment can be finalized")
        payload["status"] = status
        assessment = AssuranceAssessment(**payload)
        assessment.validate()
        conn.execute(
            "UPDATE assurance_assessments SET payload=? WHERE assessment_id=? AND sid=?",
            (json.dumps(json_safe(payload)), assessment_id, sid),
        )


def save_candidate_freeze(freeze: CandidateFreeze, db_path: str | Path | None = None) -> None:
    payload = _record_payload(freeze, CandidateFreeze)
    with _connect(db_path) as conn:
        if not conn.execute("SELECT 1 FROM sessions WHERE sid=?", (freeze.sid,)).fetchone():
            raise ValueError(f"Session '{freeze.sid}' not found")
        run = conn.execute("SELECT sid FROM runs WHERE model_id=?", (freeze.model_id,)).fetchone()
        if not run or run["sid"] != freeze.sid:
            raise ValueError("Candidate freeze must reference a saved run in the same session")
        try:
            conn.execute(
                "INSERT INTO candidate_freezes VALUES (?, ?, ?, ?, ?, ?)",
                (freeze.model_id, freeze.freeze_id, freeze.sid, freeze.candidate_fingerprint,
                 json.dumps(payload), freeze.frozen_at),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Model '{freeze.model_id}' is already frozen") from exc


def get_candidate_freeze(model_id: str, db_path: str | Path | None = None) -> dict | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT payload FROM candidate_freezes WHERE model_id=?", (model_id,)).fetchone()
    return json.loads(row["payload"]) if row else None


def save_evaluation_use(use: EvaluationUse, db_path: str | Path | None = None) -> int:
    payload = _record_payload(use, EvaluationUse)
    with _connect(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute("SELECT 1 FROM sessions WHERE sid=?", (use.sid,)).fetchone():
            raise ValueError(f"Session '{use.sid}' not found")
        run = conn.execute("SELECT sid FROM runs WHERE model_id=?", (use.model_id,)).fetchone()
        if run and run["sid"] != use.sid:
            raise ValueError("Evaluation use must reference a saved run in the same session")
        if use.purpose != "selection" and not run:
            raise ValueError("Validation use must reference a saved run in the same session")
        prior_rows = conn.execute(
            "SELECT payload FROM evaluation_uses WHERE sid=? AND "
            "(dataset_fingerprint=? OR evaluation_fingerprint=?)",
            (use.sid, use.dataset_fingerprint, use.evaluation_fingerprint),
        ).fetchall()
        prior = [json.loads(row["payload"]) for row in prior_rows]
        if use.purpose == "final":
            freeze = conn.execute(
                "SELECT payload FROM candidate_freezes WHERE model_id=? AND sid=?",
                (use.model_id, use.sid),
            ).fetchone()
            if not freeze:
                raise ValueError("Final evaluation requires the candidate to be frozen first")
            frozen = json.loads(freeze["payload"])
            if frozen["candidate_fingerprint"] != use.candidate_fingerprint:
                raise ValueError("Final evaluation candidate differs from the frozen artifact")
            if prior:
                raise ValueError("Evaluation data was already used; it cannot support an untouched final evaluation")
        conn.execute(
            "INSERT INTO evaluation_uses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (use.use_id, use.sid, use.model_id, use.dataset_fingerprint,
             use.evaluation_fingerprint, use.purpose, use.status,
             json.dumps(payload), use.created_at),
        )
        return len(prior)


def finalize_evaluation_use(
    sid: str, use_id: str, status: str, db_path: str | Path | None = None,
) -> None:
    if status not in {"completed", "failed"}:
        raise ValueError("final evaluation-use status must be completed or failed")
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload FROM evaluation_uses WHERE use_id=? AND sid=?", (use_id, sid)
        ).fetchone()
        if not row:
            raise ValueError("Evaluation use was not found in this session")
        payload = json.loads(row["payload"])
        if payload["status"] != "started":
            raise ValueError("Only a started evaluation use can be finalized")
        payload["status"] = status
        use = EvaluationUse(**payload)
        use.validate()
        conn.execute(
            "UPDATE evaluation_uses SET status=?, payload=? WHERE use_id=? AND sid=?",
            (status, json.dumps(json_safe(payload)), use_id, sid),
        )


def get_evaluation_uses(sid: str, db_path: str | Path | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT payload FROM evaluation_uses WHERE sid=? ORDER BY created_at, rowid", (sid,)
        ).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def save_evidence_ref(sid: str, evidence: EvidenceRef, db_path: str | Path | None = None) -> None:
    payload = _record_payload(evidence, EvidenceRef)
    with _connect(db_path) as conn:
        if not conn.execute("SELECT 1 FROM sessions WHERE sid=?", (sid,)).fetchone():
            raise ValueError(f"Session '{sid}' not found")
        conn.execute(
            "INSERT INTO assurance_evidence VALUES (?, ?, ?, ?, ?)",
            (evidence.evidence_id, sid, evidence.schema_version, json.dumps(payload), _now()),
        )


def save_finding(sid: str, finding: Finding, db_path: str | Path | None = None) -> None:
    payload = _record_payload(finding, Finding)
    with _connect(db_path) as conn:
        assessment = conn.execute(
            "SELECT experiment_id, spec_version, sid FROM assurance_assessments WHERE assessment_id=?",
            (finding.assessment_id,),
        ).fetchone()
        if not assessment or tuple(assessment) != (finding.experiment_id, finding.spec_version, sid):
            raise ValueError("Finding must reference a matching saved assessment scope")
        for evidence_id in finding.evidence_refs:
            evidence = conn.execute(
                "SELECT payload FROM assurance_evidence WHERE evidence_id=? AND sid=?", (evidence_id, sid)
            ).fetchone()
            if not evidence:
                raise ValueError(f"Evidence reference '{evidence_id}' is not saved in this session")
            evidence_scope = json.loads(evidence["payload"])["scope"]
            for key in ("experiment_id", "spec_version", "dataset_fingerprint"):
                if key in evidence_scope and key in finding.scope and evidence_scope[key] != finding.scope[key]:
                    raise ValueError(f"Evidence reference '{evidence_id}' has mismatched {key}")
        conn.execute(
            "INSERT INTO assurance_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (finding.finding_id, finding.assessment_id, finding.experiment_id,
             finding.spec_version, sid, finding.schema_version, json.dumps(payload), _now()),
        )


def save_provider_execution(sid: str, execution: ProviderExecution, db_path: str | Path | None = None) -> None:
    payload = _record_payload(execution, ProviderExecution)
    with _connect(db_path) as conn:
        assessment = conn.execute(
            "SELECT experiment_id, spec_version, sid, payload FROM assurance_assessments WHERE assessment_id=?",
            (execution.assessment_id,),
        ).fetchone()
        if not assessment or (
            assessment["experiment_id"], assessment["spec_version"], assessment["sid"]
        ) != (execution.experiment_id, execution.spec_version, sid):
            raise ValueError("Provider execution must reference a matching saved assessment scope")
        assessment_payload = json.loads(assessment["payload"])
        if (
            execution.scope.get("data_fingerprint") != assessment_payload.get("data_fingerprint")
            or execution.scope.get("split_id") != assessment_payload.get("split_id")
        ):
            raise ValueError("Provider execution data and split scope must match its assessment")
        conn.execute(
            "INSERT INTO provider_executions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (execution.execution_id, execution.assessment_id, execution.experiment_id,
             execution.spec_version, sid, execution.schema_version, json.dumps(payload), _now()),
        )


def save_provider_health(health: ProviderHealth, db_path: str | Path | None = None) -> None:
    payload = _record_payload(health, ProviderHealth)
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO provider_health (provider, schema_version, payload, checked_at) VALUES (?, ?, ?, ?)",
            (health.provider, health.schema_version, json.dumps(payload), health.checked_at),
        )


def get_provider_health(db_path: str | Path | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT payload FROM provider_health ORDER BY checked_at, rowid"
        ).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def get_assurance_records(sid: str, db_path: str | Path | None = None) -> dict:
    result = {
        "assessments": [], "invalidations": [], "findings": [],
        "provider_executions": [], "evidence": [],
    }
    with _connect(db_path) as conn:
        for key, table in (("assessments", "assurance_assessments"),
                           ("invalidations", "assurance_invalidations"),
                           ("findings", "assurance_findings"),
                           ("provider_executions", "provider_executions"), ("evidence", "assurance_evidence")):
            rows = conn.execute(
                f"SELECT payload FROM {table} WHERE sid=? ORDER BY created_at, rowid", (sid,)
            ).fetchall()
            result[key] = [json.loads(row["payload"]) for row in rows]
    return result


def set_day_first(file: str, columns: list[str]) -> None:
    path = str(Path(file).expanduser().resolve())
    with _connect() as conn:
        conn.execute("DELETE FROM day_first WHERE file=?", (path,))
        conn.executemany("INSERT INTO day_first VALUES (?, ?)", [(path, name) for name in dict.fromkeys(columns)])


def get_day_first(*files: str | None) -> list[str]:
    """Date columns the user called day first in any of these files."""
    paths = [str(Path(file).expanduser().resolve()) for file in files if file]
    if not _db_path().exists():
        return []
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT DISTINCT column_name FROM day_first WHERE file IN ({','.join('?' * len(paths))}) ORDER BY 1", paths
        )
        return [row[0] for row in rows]


def create_session(
    dataset_path: str, target_col: str, goal: str = "", db_path: str | Path | None = None
) -> str:
    dataset_path = str(Path(dataset_path).expanduser().resolve()) if dataset_path else ""
    sid = uuid.uuid4().hex[:12]
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
            (sid, _now(), dataset_path, target_col, goal),
        )
    return sid


def get_session(sid: str, db_path: str | Path | None = None) -> dict | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM sessions WHERE sid = ?", (sid,)).fetchone()
    return dict(row) if row else None


def set_session_goal(sid: str, goal: str, db_path: str | Path | None = None) -> bool:
    """Set the original session goal once; later question changes belong in the journal."""
    goal = str(goal).strip()[:1000]
    if not goal:
        return False
    with _connect(db_path) as conn:
        row = conn.execute("SELECT goal FROM sessions WHERE sid=?", (sid,)).fetchone()
        if row is None or row["goal"]:
            return False
        conn.execute("UPDATE sessions SET goal=? WHERE sid=?", (goal, sid))
    return True


def get_session_by_file(file: str, db_path: str | Path | None = None) -> dict | None:
    path = str(Path(file).expanduser().resolve())
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE dataset_path = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (path,),
        ).fetchone()
    return dict(row) if row else None


def find_reusable_session(
    file: str, target: str | None = None, db_path: str | Path | None = None
) -> dict | None:
    """Latest session for this file whose target is unset or compatible with the requested one."""
    path = str(Path(file).expanduser().resolve())
    with _connect(db_path) as conn:
        row = conn.execute(
            """SELECT * FROM sessions WHERE dataset_path = ?
               AND (? = '' OR COALESCE(target_col, '') IN ('', ?))
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (path, target or "", target or ""),
        ).fetchone()
    return dict(row) if row else None


def list_sessions(limit: int = 20, db_path: str | Path | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """SELECT s.*, (SELECT COUNT(*) FROM runs r WHERE r.sid = s.sid) AS run_count
               FROM sessions s ORDER BY s.created_at DESC, s.rowid DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def latest_session_id(db_path: str | Path | None = None) -> str | None:
    """The session trained in most recently, or the newest one when nothing has been trained."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT sid FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
    if row:
        return row["sid"]
    newest = list_sessions(1, db_path)
    return newest[0]["sid"] if newest else None


def require_session(sid: str) -> dict:
    session = get_session(sid)
    if session is None:
        raise Stop(f"Session '{sid}' not found.")
    return session


def ensure_session(
    sid: str | None, dataset_path: str = "", target_col: str = "", goal: str = ""
) -> str:
    if sid:
        session = get_session(sid)
        if session is None:
            raise Stop(f"Session '{sid}' not found. Omit sid to create a new session.")
        if target_col and session.get("target_col") and target_col != session["target_col"]:
            raise Stop(
                "Session target does not match the requested target.", error_code="session_binding_mismatch"
            )
        if dataset_path:
            requested = str(Path(dataset_path).expanduser().resolve())
            original = session.get("dataset_path")
            original = str(Path(original).expanduser().resolve()) if original else ""
            if requested != original:
                from .data.splitter import file_sha256

                matching = [
                    artifact for artifact in get_artifacts(sid, kind="engineered_csv")
                    if str(Path(artifact["path"]).expanduser().resolve()) == requested
                    and (artifact.get("metadata") or {}).get("sha256")
                ]
                try:
                    verified = bool(matching) and any(
                        artifact["metadata"]["sha256"] == file_sha256(requested)
                        for artifact in matching
                    )
                except OSError:
                    verified = False
                if not verified:
                    raise Stop(
                        "Dataset does not match this session or a verified engineered artifact. Create a new session for unrelated data.",
                        error_code="session_binding_mismatch",
                    )
        if target_col and not session.get("target_col"):
            with _connect() as conn:
                conn.execute("UPDATE sessions SET target_col=? WHERE sid=?", (target_col, sid))
        return sid
    return create_session(dataset_path, target_col, goal)


def save_flag(sid: str, flag: dict, db_path: str | Path | None = None) -> str:
    flag_id = flag.get("flag_id") or f"flag_{uuid.uuid4().hex[:10]}"
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO flags
               (sid, flag_id, flag_type, column_name, confidence, reasoning,
                status, user_comment, created_at, resolved_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                sid,
                flag_id,
                flag.get("flag_type"),
                flag.get("column") or flag.get("column_name"),
                float(flag.get("confidence", 0)),
                flag.get("reasoning", ""),
                flag.get("status", "pending"),
                flag.get("user_comment", ""),
                flag.get("created_at", _now()),
                flag.get("resolved_at"),
            ),
        )
    return flag_id


def resolve_flag(
    flag_id: str, status: str, comment: str = "", db_path: str | Path | None = None
) -> bool:
    if status not in {"approved", "rejected", "modified"}:
        raise ValueError("status must be approved, rejected, or modified")
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE flags SET status=?, user_comment=?, resolved_at=? WHERE flag_id=?",
            (status, comment, _now(), flag_id),
        )
    return cur.rowcount > 0


def get_resolved_flags(sid: str, db_path: str | Path | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM flags WHERE sid=? AND status != 'pending' ORDER BY created_at", (sid,)
        ).fetchall()
    return [dict(row) for row in rows]


def get_flags(sid: str, status: str | None = None, db_path: str | Path | None = None) -> list[dict]:
    query = "SELECT * FROM flags WHERE sid=?"
    params: list[Any] = [sid]
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY created_at"
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def save_run(
    sid: str,
    model_id: str,
    result: Any,
    metrics: dict,
    *,
    metadata: dict | None = None,
    artifacts: list[dict] | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Save a run and its artifact records in one transaction."""
    metadata = metadata or {}
    payload = {
        "model_id": model_id,
        "sid": sid,
        "model_name": metadata.get("model_name", getattr(result, "model_name", "")),
        "task": metadata.get("task", getattr(result, "task", "")),
        "best_params": metadata.get("best_params", getattr(result, "best_params", {})),
        "metrics": metrics,
        "top_features": metadata.get("top_features", []),
        "decision_tree_summary": metadata.get("decision_tree_summary", ""),
        "optuna_top5": metadata.get("optuna_top5", []),
        "created_at": _now(),
        "dataset_path": metadata.get("dataset_path", ""),
        "target_col": metadata.get("target_col", ""),
        "feature_names": metadata.get("feature_names", []),
        "feature_dtypes": metadata.get("feature_dtypes", {}),
        "preprocessing": metadata.get("preprocessing", {}),
        "metric_direction": metadata.get("metric_direction", "maximize"),
        "artifact_path": metadata.get("artifact_path", ""),
        "training_policy": metadata.get("training_policy", {}),
        "split_metadata": metadata.get("split_metadata", {}),
        "evaluation": metadata.get("evaluation", {}),
        "provenance": metadata.get("provenance", {}),
        "tracking": metadata.get("tracking"),
    }
    json_fields = {
        "best_params", "metrics", "top_features", "optuna_top5", "feature_names",
        "feature_dtypes", "preprocessing", "training_policy", "split_metadata", "evaluation",
        "provenance",
        "tracking",
    }
    values = [json.dumps(json_safe(payload[k])) if k in json_fields else payload[k] for k in payload]
    with _connect(db_path) as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO runs ({', '.join(payload)}) VALUES ({', '.join('?' for _ in payload)})",
            values,
        )
        for artifact in artifacts or []:
            _insert_artifact(conn, sid, model_id=model_id, **artifact)


def _decode_run(row: sqlite3.Row | None) -> dict | None:
    if not row:
        return None
    result = dict(row)
    for key in (
        "best_params", "metrics", "top_features", "optuna_top5", "feature_names",
        "feature_dtypes", "preprocessing", "training_policy", "split_metadata", "evaluation",
        "provenance",
        "tracking",
    ):
        try:
            result[key] = json.loads(result.get(key) or "null")
        except json.JSONDecodeError:
            pass
    return result


def get_run(model_id: str, db_path: str | Path | None = None) -> dict | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE model_id=?", (model_id,)).fetchone()
    return _decode_run(row)


def get_session_runs(sid: str, db_path: str | Path | None = None) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM runs WHERE sid=? ORDER BY created_at", (sid,)
        ).fetchall()
    return [_decode_run(row) for row in rows]


def _insert_artifact(
    conn: sqlite3.Connection, sid: str, kind: str, path: str,
    model_id: str | None = None, metadata: dict | None = None,
) -> str:
    artifact_id = f"artifact_{uuid.uuid4().hex[:10]}"
    artifact_metadata = {"artifact_schema_version": 1, **(metadata or {})}
    conn.execute(
        "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?)",
        (artifact_id, sid, model_id, kind, path, json.dumps(json_safe(artifact_metadata)), _now()),
    )
    return artifact_id


def save_artifact(
    sid: str,
    kind: str,
    path: str,
    model_id: str | None = None,
    metadata: dict | None = None,
    db_path: str | Path | None = None,
) -> str:
    with _connect(db_path) as conn:
        return _insert_artifact(conn, sid, kind, path, model_id, metadata)


def get_artifacts(
    sid: str, kind: str | None = None, db_path: str | Path | None = None
) -> list[dict]:
    query = "SELECT * FROM artifacts WHERE sid=?"
    params: list[Any] = [sid]
    if kind:
        query += " AND kind=?"
        params.append(kind)
    query += " ORDER BY created_at"
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metadata"] = json.loads(item["metadata"] or "{}")
        result.append(item)
    return result


def get_artifacts_by_kind(kind: str, db_path: str | Path | None = None) -> list[dict]:
    """Artifacts of one kind across every session."""
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM artifacts WHERE kind = ?", (kind,)).fetchall()
    return [dict(row) for row in rows]


def log_event(
    sid: str,
    actor: str,
    event_type: str,
    summary: str,
    payload: dict | None = None,
    db_path: str | Path | None = None,
) -> str:
    if actor not in {"user", "agent", "tool", "system"}:
        raise ValueError("actor must be user, agent, tool, or system")
    event_id = f"evt_{uuid.uuid4().hex[:10]}"
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO journal VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                None,
                sid,
                event_id,
                actor,
                event_type,
                str(summary)[:500],
                json.dumps(json_safe(payload or {})),
                _now(),
            ),
        )
    return event_id


def get_journal(
    sid: str,
    event_type: str | None = None,
    limit: int = 30,
    db_path: str | Path | None = None,
) -> list[dict]:
    query = "SELECT * FROM journal WHERE sid=?"
    params: list[Any] = [sid]
    if event_type:
        query += " AND event_type=?"
        params.append(event_type)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(max(1, min(int(limit), 100)))
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item["payload"] or "{}")
        result.append(item)
    return result


def create_decision(
    sid: str,
    decision_type: str,
    question: str,
    why_it_matters: str,
    *,
    column: str | None = None,
    options: list[str] | None = None,
    safe_answers: list[str] | None = None,
    recommended: str | None = None,
    blocking: bool = False,
    source: str = "",
    db_path: str | Path | None = None,
) -> str:
    options = options or ["approve", "reject", "unknown"]
    if blocking and not safe_answers:
        raise ValueError("Blocking decisions require at least one explicit safe_answer.")
    safe_answers = safe_answers or []
    invalid_safe_answers = [answer for answer in safe_answers if answer not in options]
    if invalid_safe_answers:
        raise ValueError(f"safe_answers must be selected from options: {options}")
    unsafe_answers = [
        answer for answer in safe_answers
        if answer.strip().casefold() in UNSAFE_DECISION_ANSWERS
    ]
    if unsafe_answers:
        raise ValueError("unknown, deferred, and rejected answers cannot be declared safe")
    with _connect(db_path) as conn:
        existing = conn.execute(
            """SELECT decision_id, options, safe_answers FROM decisions
               WHERE sid=? AND decision_type=? AND COALESCE(column_name, '')=?
               AND status='pending'""",
            (sid, decision_type, column or ""),
        ).fetchone()
        if existing:
            existing_options = json.loads(existing["options"] or "[]")
            stored_safe_answers = json.loads(existing["safe_answers"] or "[]")
            if blocking and not stored_safe_answers:
                if any(answer not in existing_options for answer in safe_answers):
                    raise ValueError(
                        f"safe_answers must be selected from existing options: {existing_options}"
                    )
                conn.execute(
                    "UPDATE decisions SET safe_answers=? WHERE decision_id=?",
                    (json.dumps(json_safe(safe_answers)), existing["decision_id"]),
                )
                if _decision_changes_assurance_scope(decision_type):
                    _invalidate_assessment_rows(
                        conn, sid, trigger="decision_scope_updated",
                        reason=f"The safe-answer policy changed for decision {existing['decision_id']}.",
                    )
            return str(existing["decision_id"])
        decision_id = f"dec_{uuid.uuid4().hex[:10]}"
        conn.execute(
            """INSERT INTO decisions
               (sid, decision_id, decision_type, column_name, question,
                why_it_matters, options, safe_answers, recommended, blocking, status,
                answer, user_comment, source, created_at, resolved_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                sid,
                decision_id,
                decision_type,
                column,
                str(question)[:500],
                str(why_it_matters)[:1000],
                json.dumps(json_safe(options)),
                json.dumps(json_safe(safe_answers)),
                recommended,
                int(bool(blocking)),
                "pending",
                None,
                "",
                source,
                _now(),
                None,
            ),
        )
        if _decision_changes_assurance_scope(decision_type):
            _invalidate_assessment_rows(
                conn, sid, trigger="decision_created",
                reason=f"A decision was added to the session: {decision_type}.",
            )
    log_event(
        sid,
        "tool",
        "decision_created",
        f"Created decision {decision_id}: {question}",
        {"decision_id": decision_id, "decision_type": decision_type, "column": column},
        db_path=db_path,
    )
    return decision_id


def get_decisions(
    sid: str,
    status: str | None = "pending",
    db_path: str | Path | None = None,
) -> list[dict]:
    query = "SELECT * FROM decisions WHERE sid=?"
    params: list[Any] = [sid]
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY created_at"
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["options"] = json.loads(item["options"] or "[]")
        item["safe_answers"] = json.loads(item.get("safe_answers") or "[]")
        item["blocking"] = bool(item["blocking"])
        item["resolution_state"] = _resolution_state(
            item["status"], item.get("answer"), item["safe_answers"]
        )
        item["safe_to_proceed"] = (
            not item["blocking"] or item["resolution_state"] == "confirmed"
        )
        result.append(item)
    return result


def get_workflow_blockers(sid: str, db_path: str | Path | None = None) -> list[dict]:
    """Return blocking decisions that have not been resolved with a safe answer."""
    return [
        decision
        for decision in get_decisions(sid, status=None, db_path=db_path)
        if decision["blocking"]
        and not decision["safe_to_proceed"]
    ]


def resolve_decision(
    decision_id: str,
    answer: str,
    comment: str = "",
    db_path: str | Path | None = None,
) -> dict | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM decisions WHERE decision_id=?", (decision_id,)
        ).fetchone()
        if not row:
            return None
        options = json.loads(row["options"] or "[]")
        safe_answers = json.loads(row["safe_answers"] or "[]")
        if options and answer not in options:
            raise ValueError(f"answer must be one of: {options}")
        changed = (
            row["status"] != "resolved"
            or row["answer"] != answer
            or row["user_comment"] != comment
        )
        conn.execute(
            """UPDATE decisions
               SET status='resolved', answer=?, user_comment=?, resolved_at=?
               WHERE decision_id=?""",
            (answer, comment, _now(), decision_id),
        )
        if changed and _decision_changes_assurance_scope(row["decision_type"]):
            _invalidate_assessment_rows(
                conn, row["sid"], trigger="decision_resolved",
                reason=f"Decision {decision_id} was resolved; the assumptions available to the assessment changed.",
            )
    item = dict(row)
    item["options"] = options
    item["safe_answers"] = safe_answers
    item["blocking"] = bool(item["blocking"])
    item["status"] = "resolved"
    item["answer"] = answer
    item["user_comment"] = comment
    item["resolution_state"] = _resolution_state("resolved", answer, safe_answers)
    item["safe_to_proceed"] = not item["blocking"] or item["resolution_state"] == "confirmed"
    log_event(
        item["sid"],
        "user",
        "decision_resolved",
        f"Resolved decision {decision_id}: {answer}",
        {
            "decision_id": decision_id,
            "answer": answer,
            "comment": comment,
            "safe_to_proceed": item["safe_to_proceed"],
        },
        db_path=db_path,
    )
    return item
