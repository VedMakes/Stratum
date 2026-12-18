from stratum.provenance import artifact_record, environment_snapshot, verify_run_artifact


def _run(path):
    return {
        "artifact_path": str(path),
        "provenance": {
            "schema_version": 1,
            "artifact": artifact_record(path),
            "environment": environment_snapshot(),
        },
    }


def test_artifact_integrity_verification_accepts_unchanged_local_file(tmp_path):
    artifact = tmp_path / "trusted.joblib"
    artifact.write_bytes(b"local artifact")

    result = verify_run_artifact(_run(artifact))

    assert "error" not in result
    assert result["warnings"] == []


def test_artifact_integrity_verification_rejects_modified_or_legacy_artifacts(tmp_path):
    artifact = tmp_path / "modified.joblib"
    artifact.write_bytes(b"original")
    run = _run(artifact)
    artifact.write_bytes(b"modified")

    modified = verify_run_artifact(run)
    legacy = verify_run_artifact({"artifact_path": str(artifact)})

    assert "checksum mismatch" in modified["error"]
    assert "no verifiable provenance" in legacy["error"]


def test_artifact_integrity_verification_rejects_unknown_manifest_version(tmp_path):
    artifact = tmp_path / "future.joblib"
    artifact.write_bytes(b"artifact")
    run = _run(artifact)
    run["provenance"]["artifact"]["schema_version"] = 2

    result = verify_run_artifact(run)

    assert "no verifiable provenance" in result["error"]


def test_artifact_integrity_verification_rejects_path_substitution(tmp_path):
    original = tmp_path / "original.joblib"
    substituted = tmp_path / "substituted.joblib"
    original.write_bytes(b"same content")
    substituted.write_bytes(b"same content")
    run = _run(original)
    run["artifact_path"] = str(substituted)

    result = verify_run_artifact(run)

    assert "path differs" in result["error"]


def test_artifact_integrity_verification_warns_on_environment_difference(tmp_path):
    import stratum.provenance as provenance

    artifact = tmp_path / "compatible.joblib"
    artifact.write_bytes(b"artifact")
    run = _run(artifact)
    saved_environment = run["provenance"]["environment"]
    saved_environment["packages"]["scikit_learn"] = "0.0-test"

    result = provenance.verify_run_artifact(run)

    assert "error" not in result
    assert any("scikit_learn version differs" in warning for warning in result["warnings"])


def test_environment_snapshot_records_selected_estimator_distribution():
    from stratum.provenance import environment_snapshot

    estimator = environment_snapshot("xgboost")["selected_estimator"]

    assert estimator["name"] == "xgboost"
    assert estimator["distribution"] == "xgboost"
    assert estimator["status"] in {"version_recorded", "version_unavailable"}
    assert (estimator["version"] is not None) == (estimator["status"] == "version_recorded")


def test_artifact_verification_warns_when_selected_estimator_version_differs(tmp_path, monkeypatch):
    import stratum.provenance as provenance

    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"artifact")
    run = _run(artifact)
    run["model_name"] = "catboost"
    run["provenance"]["schema_version"] = 3
    run["provenance"]["model"] = {"name": "catboost"}
    run["provenance"]["environment"]["selected_estimator"] = {
        "name": "catboost", "distribution": "catboost", "version": "0.0-test",
        "status": "version_recorded",
    }
    monkeypatch.setattr(provenance, "environment_snapshot", lambda model_name=None: {
        "python": run["provenance"]["environment"]["python"],
        "platform": run["provenance"]["environment"]["platform"],
        "packages": run["provenance"]["environment"]["packages"],
        "selected_estimator": {
            "name": "catboost", "distribution": "catboost", "version": "1.0-test",
            "status": "version_recorded",
        },
    })

    result = provenance.verify_run_artifact(run)

    assert any("Selected estimator distribution/version differs" in warning for warning in result["warnings"])


def test_artifact_verification_does_not_hide_missing_selected_estimator_version(tmp_path, monkeypatch):
    import stratum.provenance as provenance

    artifact = tmp_path / "legacy-model.joblib"
    artifact.write_bytes(b"artifact")
    run = _run(artifact)
    run["provenance"]["schema_version"] = 2
    run["model_name"] = "lightgbm"
    run["provenance"]["model"] = {"name": "lightgbm"}
    monkeypatch.setattr(provenance, "environment_snapshot", lambda model_name=None: {
        "python": run["provenance"]["environment"]["python"],
        "platform": run["provenance"]["environment"]["platform"],
        "packages": run["provenance"]["environment"]["packages"],
        "selected_estimator": {
            "name": "lightgbm", "distribution": "lightgbm", "version": "4.0-test",
            "status": "version_recorded",
        },
    })

    result = provenance.verify_run_artifact(run)

    assert any("was not recorded" in warning and "not assessed" in warning
               for warning in result["warnings"])


def test_artifact_verification_reports_estimator_version_unknown_at_training(tmp_path, monkeypatch):
    import stratum.provenance as provenance

    artifact = tmp_path / "unknown-version.joblib"
    artifact.write_bytes(b"artifact")
    run = _run(artifact)
    run["model_name"] = "xgboost"
    run["provenance"]["model"] = {"name": "xgboost"}
    run["provenance"]["environment"]["selected_estimator"] = {
        "name": "xgboost", "distribution": "xgboost", "version": None,
        "status": "version_unavailable",
    }
    monkeypatch.setattr(provenance, "environment_snapshot", lambda model_name=None: {
        "python": run["provenance"]["environment"]["python"],
        "platform": run["provenance"]["environment"]["platform"],
        "packages": run["provenance"]["environment"]["packages"],
        "selected_estimator": {
            "name": "xgboost", "distribution": "xgboost", "version": "3.0-test",
            "status": "version_recorded",
        },
    })

    result = provenance.verify_run_artifact(run)

    assert any("was unavailable when the model was trained" in warning
               for warning in result["warnings"])
