import sqlite3
import stat
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import pytest

from stratum.session import (
    _connect, create_session, finalize_assessment, get_artifacts, get_resolved_flags, get_run, get_session,
    get_journal, log_event, resolve_flag, save_artifact, save_flag, save_run,
)
from stratum.assurance import (
    AssuranceAssessment, CandidateFreeze, EvaluationUse, EvidenceRef, ExperimentSpec,
    Finding, ProviderExecution,
)
from stratum.session import (
    finalize_evaluation_use, get_assurance_records, get_candidate_freeze,
    get_evaluation_uses, get_experiment_specs, get_provider_health, save_assessment,
    save_candidate_freeze, save_evaluation_use, save_evidence_ref,
    save_experiment_spec, save_finding, save_provider_execution,
    save_provider_health,
)


class Result:
    model_name = "random_forest"
    task = "classification"
    best_params = {"n_estimators": 10}


def test_session_flag_run_and_artifact_roundtrip(tmp_path):
    sid = create_session("/tmp/data.csv", "target")
    assert get_session(sid)["target_col"] == "target"
    flag_id = save_flag(sid, {"flag_type": "id_col", "column": "id", "confidence": .9})
    assert resolve_flag(flag_id, "approved", "known key")
    assert get_resolved_flags(sid)[0]["user_comment"] == "known key"
    save_run(
        sid,
        "run_1",
        Result(),
        {"accuracy": .8},
        metadata={
            "feature_names": ["x"],
            "training_policy": {"preset": "fast"},
            "split_metadata": {"strategy": "group", "split_id": "split_1"},
            "evaluation": {"comparison": {"metric": "f1_weighted", "improvement": .1}},
            "provenance": {"schema_version": 1, "artifact": {"sha256": "abc"}},
        },
    )
    run = get_run("run_1")
    assert run["metrics"]["accuracy"] == .8
    assert run["training_policy"]["preset"] == "fast"
    assert run["split_metadata"]["split_id"] == "split_1"
    assert run["evaluation"]["comparison"]["improvement"] == .1
    assert run["provenance"]["artifact"]["sha256"] == "abc"
    save_artifact(sid, "split_train", str(tmp_path / "train.csv"))
    saved_artifact = get_artifacts(sid, "split_train")[0]
    assert saved_artifact["kind"] == "split_train"
    assert saved_artifact["metadata"]["artifact_schema_version"] == 1


def test_existing_decision_table_gets_safe_answers_column(tmp_path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("""CREATE TABLE decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, sid TEXT, decision_id TEXT UNIQUE,
            decision_type TEXT, column_name TEXT, question TEXT, why_it_matters TEXT,
            options TEXT, recommended TEXT, blocking INTEGER DEFAULT 0,
            status TEXT DEFAULT 'pending', answer TEXT, user_comment TEXT,
            source TEXT, created_at TEXT, resolved_at TEXT
        )""")
        conn.execute("""CREATE TABLE runs (
            model_id TEXT PRIMARY KEY, sid TEXT, model_name TEXT, task TEXT,
            best_params TEXT, metrics TEXT, top_features TEXT,
            decision_tree_summary TEXT, optuna_top5 TEXT, created_at TEXT,
            dataset_path TEXT, target_col TEXT, feature_names TEXT,
            feature_dtypes TEXT, preprocessing TEXT, metric_direction TEXT,
            artifact_path TEXT, training_policy TEXT
        )""")

    with _connect(db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(decisions)")}
        run_columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}

    assert "safe_answers" in columns
    assert "split_metadata" in run_columns
    assert "evaluation" in run_columns
    assert "provenance" in run_columns


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_session_database_is_owner_only(tmp_path):
    db_path = tmp_path / "private" / "sessions.db"

    with _connect(db_path):
        pass

    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600


def test_multiple_processes_can_write_to_shared_session_database(tmp_path, monkeypatch):
    db_path = tmp_path / "shared" / "sessions.db"
    monkeypatch.setenv("STRATUM_SQLITE_BUSY_TIMEOUT_MS", "15000")
    sid = create_session("/tmp/shared.csv", "target", db_path=db_path)
    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=6, mp_context=context) as pool:
        futures = [
            pool.submit(
                log_event, sid, "tool", "concurrent_write", f"event {index}",
                {"index": index}, str(db_path),
            )
            for index in range(18)
        ]
        event_ids = [future.result(timeout=30) for future in futures]

    saved = get_journal(sid, event_type="concurrent_write", limit=100, db_path=db_path)
    assert len(set(event_ids)) == 18
    assert len(saved) == 18
    assert {item["payload"]["index"] for item in saved} == set(range(18))


def test_sqlite_busy_timeout_configuration_is_validated(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATUM_SQLITE_BUSY_TIMEOUT_MS", "not-a-number")

    with pytest.raises(ValueError, match="STRATUM_SQLITE_BUSY_TIMEOUT_MS"):
        _connect(tmp_path / "invalid-timeout.db")


def _spec(sid, version=1):
    return ExperimentSpec(
        experiment_id="exp_local", sid=sid, version=version,
        objective="Estimate the requested outcome", task="classification",
        target_column="target", dataset_fingerprint="sha256:source",
        row_unit="one row per entity snapshot", prediction_time="snapshot_time",
        feature_availability={"feature": {"state": "unknown"}},
        split_policy={"strategy": "temporal", "time_column": "snapshot_time"},
        primary_metric="f1", metric_direction="maximize",
    )


def test_assurance_records_validate_scope_and_roundtrip_without_replacing_legacy(tmp_path):
    sid = create_session("/tmp/data.csv", "target")
    save_run(sid, "legacy_run", Result(), {"accuracy": .75})
    spec = _spec(sid)
    save_experiment_spec(spec)
    assessment = AssuranceAssessment(
        assessment_id="assess_1", experiment_id=spec.experiment_id, spec_version=1,
        sid=sid, mode="assurance", status="planned", data_fingerprint=spec.dataset_fingerprint,
        policy_version="1.0.0", created_at="2026-01-01T00:00:00Z", split_id="split_1",
    )
    save_assessment(assessment)
    evidence = EvidenceRef(
        evidence_id="evidence_1", kind="data_contract", uri="local:contract",
        sha256="sha256:evidence", scope={"experiment_id": spec.experiment_id, "spec_version": 1},
    )
    save_evidence_ref(sid, evidence)
    finding = Finding(
        finding_id="finding_1", rule_id="FEATURE_AVAILABILITY_UNKNOWN", rule_version="1.0.0",
        assessment_id="assess_1", experiment_id=spec.experiment_id, spec_version=1,
        stage="framing", status="blocked", severity="high", title="Availability unknown",
        observation="Feature timing has not been confirmed.", why_it_matters="It may not exist at scoring time.",
        required_action="Ask the data owner.", evidence_refs=["evidence_1"],
        scope={"feature": "feature", "dataset_fingerprint": spec.dataset_fingerprint},
    )
    save_finding(sid, finding)
    execution = ProviderExecution(
        execution_id="provider_1", assessment_id="assess_1", experiment_id=spec.experiment_id,
        spec_version=1, provider="pandera", provider_version=None, capability="data_contract",
        status="not_installed", config_digest=None, started_at="2026-01-01T00:00:00Z",
        completed_at=None, external_execution_id=None, artifact_uri=None, error=None,
        scope={"data_fingerprint": spec.dataset_fingerprint, "split_id": "split_1"},
    )
    save_provider_execution(sid, execution)

    records = get_assurance_records(sid)
    assert get_run("legacy_run")["metrics"]["accuracy"] == .75
    assert get_experiment_specs(sid) == [spec.__dict__]
    assert records["assessments"] == [assessment.__dict__]
    assert records["findings"] == [finding.__dict__]
    assert records["provider_executions"] == [execution.__dict__]
    assert records["evidence"] == [evidence.__dict__]
    assert records["provider_executions"][0]["status"] == "not_installed"

    from stratum.assurance import ProviderHealth
    health = ProviderHealth(
        provider="pandera", installed=False, version=None, capabilities=[],
        status="not_installed", checked_at="2026-01-01T00:00:00Z", detail="Package absent",
    )
    save_provider_health(health)
    assert get_provider_health() == [health.__dict__]


def test_assurance_persistence_rejects_stale_data_and_mismatched_evidence(tmp_path):
    sid = create_session("/tmp/data.csv", "target")
    spec = _spec(sid)
    save_experiment_spec(spec)
    stale = AssuranceAssessment(
        assessment_id="stale", experiment_id=spec.experiment_id, spec_version=1,
        sid=sid, mode="assurance", status="planned", data_fingerprint="sha256:changed",
        policy_version="1.0.0", created_at="2026-01-01T00:00:00Z",
    )
    import pytest
    with pytest.raises(ValueError, match="must match"):
        save_assessment(stale)
    assessment = AssuranceAssessment(
        assessment_id="current", experiment_id=spec.experiment_id, spec_version=1,
        sid=sid, mode="assurance", status="planned", data_fingerprint=spec.dataset_fingerprint,
        policy_version="1.0.0", created_at="2026-01-01T00:00:00Z",
    )
    save_assessment(assessment)
    evidence = EvidenceRef(
        evidence_id="wrong_scope", kind="audit", uri="local:audit", sha256="sha256:item",
        scope={"experiment_id": "another_experiment", "spec_version": 1},
    )
    save_evidence_ref(sid, evidence)
    finding = Finding(
        finding_id="bad_finding", rule_id="R1", rule_version="1", assessment_id="current",
        experiment_id=spec.experiment_id, spec_version=1, stage="framing", status="warning",
        severity="medium", title="Finding", observation="Observed", why_it_matters="Reason",
        required_action="Review", evidence_refs=["wrong_scope"], scope={"experiment_id": spec.experiment_id},
    )
    with pytest.raises(ValueError, match="mismatched experiment_id"):
        save_finding(sid, finding)


def test_assurance_records_reject_missing_fields_and_wrong_scope():
    import pytest

    with pytest.raises(ValueError, match="Missing ExperimentSpec fields"):
        ExperimentSpec.from_dict({"experiment_id": "exp"})
    with pytest.raises(ValueError, match="unknown"):
        _spec("sid").__class__(**{**_spec("sid").__dict__, "feature_availability": {"x": {"state": "maybe"}}}).validate()


def test_experiment_spec_validates_explicit_time_series_plan():
    import pytest

    plan = {
        "strategy": "time_series", "time_column": "snapshot_time",
        "n_splits": 3, "gap_periods": 1, "rationale": "Rows arrive over time",
    }
    spec = _spec("sid")
    assert ExperimentSpec.from_dict({**spec.__dict__, "validation_plan": plan}).validation_plan == plan
    for invalid_plan, message in (
        ({**plan, "strategy": "random"}, "strategy must be time_series"),
        ({**plan, "n_splits": 1}, "n_splits must be an integer"),
        ({**plan, "n_splits": True}, "n_splits must be an integer"),
        ({**plan, "gap_periods": -1}, "gap_periods must be a non-negative integer"),
        ({**plan, "gap_periods": 1.5}, "gap_periods must be a non-negative integer"),
        ({**plan, "time_column": 7}, "time_column must be a non-empty string"),
        ({**plan, "rationale": "  "}, "rationale must be a non-empty string"),
        ({**plan, "unknown": "ignored"}, "Unknown validation_plan fields"),
    ):
        with pytest.raises(ValueError, match=message):
            ExperimentSpec.from_dict({**spec.__dict__, "validation_plan": invalid_plan})
    with pytest.raises(ValueError, match="cannot be the target column"):
        ExperimentSpec.from_dict({
            **spec.__dict__, "validation_plan": {**plan, "time_column": "target"},
        })
    with pytest.raises(ValueError, match="requires a temporal or predefined outer split"):
        ExperimentSpec.from_dict({
            **spec.__dict__, "split_policy": {"strategy": "stratified"},
            "validation_plan": plan,
        })


def test_session_paths_are_canonical_at_creation(tmp_path, monkeypatch):
    from stratum.session import get_session_by_file

    monkeypatch.chdir(tmp_path)
    sid = create_session("relative.csv", "target")
    assert get_session(sid)["dataset_path"] == str(tmp_path / "relative.csv")
    assert get_session_by_file("relative.csv")["sid"] == sid
    assert get_session_by_file(str(tmp_path / "relative.csv"))["sid"] == sid

    monkeypatch.setenv("HOME", str(tmp_path))
    home_sid = create_session("~/home.csv", "target")
    assert get_session(home_sid)["dataset_path"] == str(tmp_path / "home.csv")
    assert get_session_by_file("~/home.csv")["sid"] == home_sid


def test_session_binding_requires_verified_derived_data(tmp_path):
    from stratum.common import Stop
    from stratum.session import ensure_session, save_artifact
    from stratum.data.splitter import file_sha256

    source = tmp_path / "source.csv"
    derived = tmp_path / "derived.csv"
    source.write_text("x,target\n1,0\n")
    derived.write_text("x,extra,target\n1,2,0\n")
    sid = create_session(str(source), "")
    assert ensure_session(sid, str(source), "target") == sid
    assert get_session(sid)["target_col"] == "target"
    with pytest.raises(Stop) as stopped:
        ensure_session(sid, str(source), "other")
    assert stopped.value.reply["error_code"] == "session_binding_mismatch"
    with pytest.raises(Stop) as stopped:
        ensure_session(sid, str(derived), "target")
    assert stopped.value.reply["error_code"] == "session_binding_mismatch"
    save_artifact(sid, "engineered_csv", str(derived), metadata={"sha256": file_sha256(derived)})
    assert ensure_session(sid, str(derived), "target") == sid
    derived.write_text("x,extra,target\n1,99,0\n")
    with pytest.raises(Stop) as stopped:
        ensure_session(sid, str(derived), "target")
    assert stopped.value.reply["error_code"] == "session_binding_mismatch"


def test_assessment_only_authorizes_training_after_successful_finalization():
    sid = create_session("/tmp/data.csv", "target")
    spec = _spec(sid)
    save_experiment_spec(spec)
    assessment = AssuranceAssessment(
        assessment_id="running_assessment", experiment_id=spec.experiment_id,
        spec_version=1, sid=sid, mode="assurance", status="running",
        data_fingerprint=spec.dataset_fingerprint, policy_version="1.0.0",
        created_at="2026-01-01T00:00:00Z", split_id="split_exact",
    )
    save_assessment(assessment)

    finalize_assessment(sid, assessment.assessment_id, "ready_for_training")
    assert get_assurance_records(sid)["assessments"][0]["status"] == "ready_for_training"
    with pytest.raises(ValueError, match="Only a running"):
        finalize_assessment(sid, assessment.assessment_id, "ready_for_training")


def test_evaluation_ledger_records_reuse_and_requires_candidate_freeze_for_final():
    sid = create_session("/tmp/data.csv", "target")
    save_run(sid, "ledger_model", Result(), {"accuracy": .75})
    freeze = CandidateFreeze(
        freeze_id="freeze_ledger", sid=sid, model_id="ledger_model",
        candidate_fingerprint="candidate_sha", artifact_sha256="artifact_sha",
        dataset_fingerprint="training_sha", target_column="target", feature_names=["feature"],
        metric="accuracy", metric_direction="maximize", frozen_at="2026-01-01T00:00:00Z",
    )
    save_candidate_freeze(freeze)
    assert get_candidate_freeze("ledger_model") == freeze.__dict__

    validation = EvaluationUse(
        use_id="use_validation", sid=sid, model_id="ledger_model",
        dataset_fingerprint="holdout_sha", evaluation_fingerprint="holdout_rows",
        target_column="target", purpose="validation", status="started",
        created_at="2026-01-01T00:00:01Z",
    )
    assert save_evaluation_use(validation) == 0
    finalize_evaluation_use(sid, validation.use_id, "completed")
    final = EvaluationUse(
        use_id="use_final", sid=sid, model_id="ledger_model",
        dataset_fingerprint="holdout_sha", evaluation_fingerprint="holdout_rows",
        target_column="target", purpose="final", status="started",
        created_at="2026-01-01T00:00:02Z", candidate_fingerprint="candidate_sha",
    )
    with pytest.raises(ValueError, match="already used"):
        save_evaluation_use(final)
    assert get_evaluation_uses(sid)[0]["status"] == "completed"
