import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from stratum.integrations import dvc_lineage
from stratum.integrations.dvc_lineage import DvcDatasetLineageProvider
from stratum.data.splitter import file_sha256
from stratum.session import get_artifacts
from stratum.tools.tool_report import run_report
from stratum.tools.tool_lineage import run_lineage


def _git_repo(tmp_path):
    root = tmp_path / "project with spaces"
    root.mkdir()
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True, text=True)
    dataset = root / "data" / "customer file.csv"
    dataset.parent.mkdir()
    dataset.write_text("id,value\n1,4\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "--", str(dataset.relative_to(root))], check=True)
    subprocess.run([
        "git", "-C", str(root), "-c", "user.name=Test", "-c",
        "user.email=test@example.invalid", "commit", "-m", "Add dataset",
    ], check=True, capture_output=True, text=True)
    return root, dataset


def _dvc_project(root, dataset):
    (root / ".dvc").mkdir()
    (root / ".dvc" / "config").write_text("[core]\n    analytics = false\n", encoding="utf-8")
    (root / "dvc.yaml").write_text("stages: {}\n", encoding="utf-8")
    (root / "dvc.lock").write_text("schema: '2.0'\nstages: {}\n", encoding="utf-8")
    dataset.with_name(dataset.name + ".dvc").write_text(
        "outs:\n- md5: 0123456789abcdef\n  path: customer file.csv\n", encoding="utf-8",
    )


def test_git_lineage_records_commit_and_exact_path_with_spaces(tmp_path, monkeypatch):
    _, dataset = _git_repo(tmp_path)
    real_which = shutil.which
    monkeypatch.setattr(dvc_lineage.shutil, "which", lambda name: None if name == "dvc" else real_which(name))

    result = DvcDatasetLineageProvider().inspect(dataset)

    assert result["git"]["status"] == "available"
    assert len(result["git"]["commit"]) == 40
    assert result["git"]["dataset_relative_path"] == "data/customer file.csv"
    assert result["git"]["dataset_tracked_by_git"] is True
    assert result["git"]["dataset_worktree_status"] == "clean"
    assert result["dvc"]["status"] == "not_detected"
    assert result["dataset_sha256"]


def test_dvc_project_without_cli_is_explicitly_not_assessed(tmp_path, monkeypatch):
    root, dataset = _git_repo(tmp_path)
    _dvc_project(root, dataset)
    real_which = shutil.which
    monkeypatch.setattr(dvc_lineage.shutil, "which", lambda name: None if name == "dvc" else real_which(name))

    result = DvcDatasetLineageProvider().inspect(dataset)

    assert result["dvc"]["status"] == "not_installed"
    assert result["dvc"]["content_hashes"]["status"] == "parsed"
    assert result["dvc"]["content_hashes"]["references"] == [{
        "metadata_file": "data/customer file.csv.dvc",
        "stage": None,
        "kind": "outs",
        "path": "customer file.csv",
        "repository_path": "data/customer file.csv",
        "algorithm": "md5",
        "digest": "0123456789abcdef",
    }]
    assert {item["path"] for item in result["dvc"]["metadata_files"]} >= {
        ".dvc/config", "dvc.yaml", "dvc.lock", "data/customer file.csv.dvc",
    }
    assert "pipeline_status" in result["dvc"]
    assert result["dvc"]["pipeline_status"]["status"] == "not_assessed"


def test_dvc_content_hash_paths_respect_sidecar_working_directory(tmp_path, monkeypatch):
    root, dataset = _git_repo(tmp_path)
    _dvc_project(root, dataset)
    dataset.with_name(dataset.name + ".dvc").write_text(
        "wdir: ..\nouts:\n- md5: sidecar-hash\n  path: data/customer file.csv\n",
        encoding="utf-8",
    )
    (root / "dvc.lock").write_text(
        "schema: '2.0'\nstages:\n  preprocess:\n    deps:\n    - path: data/customer file.csv\n      md5: pipeline-hash\n",
        encoding="utf-8",
    )
    real_which = shutil.which
    monkeypatch.setattr(dvc_lineage.shutil, "which", lambda name: None if name == "dvc" else real_which(name))

    result = DvcDatasetLineageProvider().inspect(dataset)

    references = result["dvc"]["content_hashes"]["references"]
    assert {(item["metadata_file"], item["kind"], item["digest"]) for item in references} == {
        ("data/customer file.csv.dvc", "outs", "sidecar-hash"),
        ("dvc.lock", "deps", "pipeline-hash"),
    }


def test_invalid_dvc_sidecar_working_directory_is_not_reported_as_parsed(tmp_path, monkeypatch):
    root, dataset = _git_repo(tmp_path)
    _dvc_project(root, dataset)
    dataset.with_name(dataset.name + ".dvc").write_text(
        "wdir: 5\nouts:\n- md5: sidecar-hash\n  path: customer file.csv\n",
        encoding="utf-8",
    )
    real_which = shutil.which
    monkeypatch.setattr(dvc_lineage.shutil, "which", lambda name: None if name == "dvc" else real_which(name))

    result = DvcDatasetLineageProvider().inspect(dataset)

    assert result["dvc"]["content_hashes"]["status"] == "not_assessed"
    assert result["dvc"]["content_hashes"]["reason"] == "invalid_dvc_working_directory"


def test_nonmapping_dvc_metadata_is_not_reported_as_parsed(tmp_path, monkeypatch):
    root, dataset = _git_repo(tmp_path)
    _dvc_project(root, dataset)
    (root / "dvc.lock").write_text("- malformed-root\n", encoding="utf-8")
    real_which = shutil.which
    monkeypatch.setattr(dvc_lineage.shutil, "which", lambda name: None if name == "dvc" else real_which(name))

    result = DvcDatasetLineageProvider().inspect(dataset)

    assert result["dvc"]["content_hashes"]["status"] == "not_assessed"
    assert result["dvc"]["content_hashes"]["reason"] == "dvc_metadata_root_not_mapping"


def test_dvc_local_status_uses_json_without_remote_or_mutating_commands(tmp_path, monkeypatch):
    root, dataset = _git_repo(tmp_path)
    _dvc_project(root, dataset)
    commands = []
    real_run = dvc_lineage._run

    def fake_run(command, cwd, timeout=dvc_lineage.COMMAND_TIMEOUT_SECONDS):
        if command[0] != "/fake/dvc":
            return real_run(command, cwd, timeout)
        commands.append(command)
        if command[1:] == ["--version"]:
            return SimpleNamespace(returncode=0, stdout="DVC version 3.67.1\n", stderr="")
        if command[1] == "status":
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"train": [{"changed deps": {"data/customer file.csv": "modified"}}]}),
                stderr="",
            )
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"unchanged": ["data/customer file.csv"]}),
            stderr="",
        )

    monkeypatch.setattr(dvc_lineage, "_run", fake_run)
    real_which = shutil.which
    monkeypatch.setattr(dvc_lineage.shutil, "which", lambda name: "/fake/dvc" if name == "dvc" else real_which(name))

    result = DvcDatasetLineageProvider().inspect(dataset)

    assert result["dvc"]["status"] == "executed"
    assert result["dvc"]["version"] == "DVC version 3.67.1"
    assert result["dvc"]["interpretation"] == "changes_detected"
    assert result["dvc"]["data_status"]["interpretation"] == "no_changes_reported"
    assert commands == [
        ["/fake/dvc", "--version"],
        ["/fake/dvc", "status", "--json", "--no-updates"],
        ["/fake/dvc", "data", "status", "--json", "--unchanged"],
    ]
    assert all(not any(flag in command for flag in ("--remote", "--cloud")) for command in commands)
    assert not any(command[1] in {"pull", "push", "repro", "checkout", "init"} for command in commands if len(command) > 1)


@pytest.mark.parametrize(("payload", "expected"), [
    ({}, "no_changes_reported"),
    ({"unchanged": ["data.csv"]}, "no_changes_reported"),
    ({"uncommitted": {"modified": ["data.csv"]}}, "changes_detected"),
    ({"committed": {"renamed": [{"old": "old.csv", "new": "new.csv"}]}}, "changes_detected"),
    ({"untracked": ["new.csv"]}, "changes_detected"),
    ({"git": {"is_dirty": False}}, "unrecognized"),
    ({"uncommitted": {"unexpected": ["data.csv"]}}, "unrecognized"),
    ({"unchanged": "data.csv"}, "unrecognized"),
])
def test_dvc_data_status_interprets_compacted_json(payload, expected):
    assert dvc_lineage._data_interpretation(payload) == expected


def test_dvc_status_timeout_is_unavailable_not_clean(tmp_path, monkeypatch):
    root, dataset = _git_repo(tmp_path)
    _dvc_project(root, dataset)
    real_which = shutil.which
    monkeypatch.setattr(
        dvc_lineage.shutil, "which",
        lambda name: "/fake/dvc" if name == "dvc" else real_which(name),
    )

    def timeout_status(command, cwd, timeout=dvc_lineage.COMMAND_TIMEOUT_SECONDS):
        if command[:2] == ["/fake/dvc", "--version"]:
            return SimpleNamespace(returncode=0, stdout="3.67.1", stderr="")
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(dvc_lineage, "_run", timeout_status)
    result = DvcDatasetLineageProvider().inspect(dataset)

    assert result["dvc"]["status"] == "not_assessed"
    assert result["dvc"]["pipeline_status"] == {"status": "unavailable", "reason": "timeout"}


def test_pipeline_status_retries_when_cli_rejects_no_updates_option(tmp_path, monkeypatch):
    commands = []

    def fake_run(command, cwd, timeout=dvc_lineage.COMMAND_TIMEOUT_SECONDS):
        commands.append(command)
        if "--no-updates" in command:
            return SimpleNamespace(
                returncode=2, stdout="",
                stderr="ERROR: unrecognized arguments: --no-updates",
            )
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(dvc_lineage, "_run", fake_run)

    result = dvc_lineage._dvc_command_status(
        ["/fake/dvc", "status", "--json", "--no-updates"], tmp_path, "pipeline",
    )

    assert result == {
        "status": "executed",
        "interpretation": "no_changes_reported",
        "result": {},
        "compatibility_adjustment": "removed_unsupported_no_updates_flag",
    }
    assert commands == [
        ["/fake/dvc", "status", "--json", "--no-updates"],
        ["/fake/dvc", "status", "--json"],
    ]


@pytest.mark.skipif(shutil.which("dvc") is None, reason="DVC CLI is optional and not installed")
def test_real_dvc_cli_detects_changed_dependency_without_remote(tmp_path):
    root = tmp_path / "DVC project with spaces"
    root.mkdir()
    dvc = shutil.which("dvc")
    assert dvc is not None

    def run_dvc(*args):
        subprocess.run(
            [dvc, *args], cwd=root, capture_output=True, text=True,
            check=True, timeout=90,
        )

    run_dvc("init", "--no-scm")
    run_dvc("config", "core.analytics", "false")
    dataset = root / "customer file.csv"
    dataset.write_text("value\n1\n", encoding="utf-8")
    (root / "generate.py").write_text(
        "from pathlib import Path\n"
        "value = Path('customer file.csv').read_text(encoding='utf-8')\n"
        "Path('generated.csv').write_text(value, encoding='utf-8')\n",
        encoding="utf-8",
    )
    (root / "dvc.yaml").write_text(
        "stages:\n"
        "  generate:\n"
        "    cmd: python generate.py\n"
        "    deps:\n"
        "      - customer file.csv\n"
        "      - generate.py\n"
        "    outs:\n"
        "      - generated.csv\n",
        encoding="utf-8",
    )
    run_dvc("repro")

    provider = DvcDatasetLineageProvider()
    clean = provider.inspect(dataset)

    assert clean["dvc"]["status"] == "executed"
    assert clean["dvc"]["pipeline_status"]["interpretation"] == "no_changes_reported"
    assert clean["dvc"]["data_status"]["interpretation"] == "no_changes_reported"
    assert any(
        item["metadata_file"] == "dvc.lock" and item["kind"] == "deps"
        and item["repository_path"] == "customer file.csv"
        for item in clean["dvc"]["content_hashes"]["references"]
    )

    dataset.write_text("value\n2\n", encoding="utf-8")
    stale = provider.inspect(dataset)

    assert stale["dvc"]["status"] == "executed"
    assert stale["dvc"]["pipeline_status"]["interpretation"] == "changes_detected"


def test_lineage_tool_binds_repository_snapshot_to_session_dataset(tmp_path, monkeypatch):
    import pandas as pd
    from stratum.tools import tool_lineage
    from stratum.tools.tool_profile import run_profile

    dataset = tmp_path / "training data.csv"
    pd.DataFrame({"feature": [1, 2], "target": [0, 1]}).to_csv(dataset, index=False)
    profile = run_profile(str(dataset), target="target")
    observed = {
        "dataset_path": str(dataset.resolve()),
        "dataset_sha256": file_sha256(dataset),
        "git": {"status": "not_a_repository"},
        "dvc": {"status": "not_detected", "metadata_files": []},
    }
    monkeypatch.setattr(
        tool_lineage.DvcDatasetLineageProvider, "inspect", lambda self, path: observed,
    )

    result = run_lineage(str(dataset), sid=profile["sid"])

    assert result["dataset_sha256"] == observed["dataset_sha256"]
    artifacts = get_artifacts(profile["sid"], kind="repository_lineage")
    assert len(artifacts) == 1
    assert artifacts[0]["metadata"]["dataset_sha256"] == observed["dataset_sha256"]
    report = run_report(sid=profile["sid"])
    assert report["diagnostics"]["repository_lineage"]["summary"]["dataset_sha256"] == observed["dataset_sha256"]


def test_training_lineage_uses_only_matching_dataset_snapshot(tmp_path):
    import pandas as pd
    from stratum.session import create_session, save_artifact
    from stratum.tools.tool_train import _repository_lineage

    dataset = tmp_path / "training.csv"
    pd.DataFrame({"feature": [1], "target": [0]}).to_csv(dataset, index=False)
    digest = file_sha256(dataset)
    sid = create_session(str(dataset), "target")
    save_artifact(sid, "repository_lineage", str(dataset), metadata={
        "dataset_sha256": digest,
        "git": {"status": "available", "commit": "abc"},
        "dvc": {"status": "not_installed"},
    })
    save_artifact(sid, "repository_lineage", str(dataset), metadata={
        "dataset_sha256": "different-digest",
        "git": {"status": "available", "commit": "newer"},
        "dvc": {"status": "executed"},
    })

    snapshots = _repository_lineage(sid, digest)

    assert len(snapshots) == 1
    assert snapshots[0]["git"]["commit"] == "abc"
