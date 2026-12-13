from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ..data.splitter import file_sha256


COMMAND_TIMEOUT_SECONDS = 30
MAX_STATUS_BYTES = 2_000_000


def _run(command: list[str], cwd: Path, timeout: int = COMMAND_TIMEOUT_SECONDS):
    return subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False,
    )


def _git_snapshot(source: Path) -> dict:
    git = shutil.which("git")
    if not git:
        return {"status": "not_installed", "commit": None, "branch": None}
    try:
        result = _run([git, "-C", str(source.parent), "rev-parse", "--show-toplevel"], source.parent, 5)
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": "git_root_timeout"}
    if result.returncode:
        return {"status": "not_a_repository", "commit": None, "branch": None}

    root = Path(result.stdout.strip()).resolve()
    relative = source.relative_to(root).as_posix()
    try:
        commit = _run([git, "-C", str(root), "rev-parse", "HEAD"], root, 5)
        branch = _run([git, "-C", str(root), "branch", "--show-current"], root, 5)
        tracked = _run([git, "-C", str(root), "ls-files", "--error-unmatch", "--", relative], root, 5)
        changed = _run([git, "-C", str(root), "status", "--porcelain", "--", relative], root, 5)
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "root": str(root), "reason": "git_metadata_timeout"}

    if commit.returncode:
        return {"status": "unavailable", "root": str(root), "reason": "git_commit_unavailable"}
    tracked_by_git = tracked.returncode == 0
    if tracked.returncode not in {0, 1} or changed.returncode:
        dataset_worktree_status = "unavailable"
    elif changed.stdout.strip():
        dataset_worktree_status = changed.stdout.strip()
    else:
        dataset_worktree_status = "clean" if tracked_by_git else "untracked_or_ignored"
    return {
        "status": "available",
        "root": str(root),
        "commit": commit.stdout.strip(),
        "branch": branch.stdout.strip() if branch.returncode == 0 else None,
        "dataset_relative_path": relative,
        "dataset_tracked_by_git": tracked_by_git if tracked.returncode in {0, 1} else None,
        "dataset_worktree_status": dataset_worktree_status,
    }


def _dvc_root(source: Path, git: dict) -> Path | None:
    git_root = Path(git["root"]) if git.get("root") else None
    sidecar = Path(f"{source}.dvc")
    sidecar_root = source.parent if sidecar.is_file() else None
    current = source.parent
    while True:
        if (current / ".dvc").is_dir() or (current / "dvc.yaml").is_file():
            return current
        if current == git_root or current.parent == current:
            return sidecar_root
        current = current.parent


def _dvc_metadata(root: Path, source: Path) -> list[dict]:
    candidates = [root / ".dvc" / "config", root / "dvc.yaml", root / "dvc.lock"]
    sidecar = Path(f"{source}.dvc")
    if sidecar.parent == root or root in sidecar.parents:
        candidates.append(sidecar)
    result = []
    for path in candidates:
        if path.is_file():
            result.append({
                "path": path.relative_to(root).as_posix(),
                "sha256": file_sha256(path),
            })
    return result


def _dvc_content_hashes(root: Path, source: Path, metadata: list[dict]) -> dict:
    try:
        import yaml
    except ImportError:
        return {"status": "not_assessed", "reason": "yaml_parser_not_installed", "references": []}

    source_resolved = source.resolve()
    references = []
    issues = []

    def visit(value, file_path: str, context: tuple[str, ...] = ()) -> None:
        if isinstance(value, dict):
            data_path = value.get("path")
            digest_key = next((key for key in ("md5", "etag", "checksum") if value.get(key)), None)
            if isinstance(data_path, str) and digest_key:
                normalized = data_path.replace("\\", "/").removeprefix("./")
                stage_index = context.index("stages") if "stages" in context else -1
                stage_name = (
                    context[stage_index + 1]
                    if stage_index >= 0 and stage_index + 1 < len(context)
                    else None
                )
                if path.suffix == ".dvc":
                    working_dir = document.get("wdir", ".")
                    if not isinstance(working_dir, str):
                        issues.append("invalid_dvc_working_directory")
                        return
                    base = path.parent / working_dir
                else:
                    base = root
                referenced_path = (base / Path(normalized)).resolve()
                if referenced_path == source_resolved:
                    references.append({
                        "metadata_file": file_path,
                        "stage": stage_name,
                        "kind": next((item for item in reversed(context) if item in {"deps", "outs"}), None),
                        "path": normalized,
                        "repository_path": source.relative_to(root).as_posix(),
                        "algorithm": digest_key,
                        "digest": str(value[digest_key]),
                    })
            for key, item in value.items():
                visit(item, file_path, context + (str(key),))
        elif isinstance(value, list):
            for item in value:
                visit(item, file_path, context)

    try:
        for item in metadata:
            path = root / item["path"]
            if path.suffix not in {".dvc", ".lock"}:
                continue
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                return {
                    "status": "not_assessed",
                    "reason": "dvc_metadata_root_not_mapping",
                    "references": references,
                }
            visit(document, item["path"])
    except (OSError, yaml.YAMLError):
        return {"status": "not_assessed", "reason": "dvc_metadata_unreadable", "references": []}
    if issues:
        return {"status": "not_assessed", "reason": issues[0], "references": references}
    return {"status": "parsed", "references": references}


def _git_metadata_status(git: dict, dvc_root: Path, metadata: list[dict]) -> str:
    if git.get("status") != "available":
        return "not_assessed"
    root = Path(git["root"])
    try:
        paths = [(dvc_root / item["path"]).relative_to(root).as_posix() for item in metadata]
    except ValueError:
        return "outside_git_repository"
    if not paths:
        return "no_git_metadata_files"
    executable = shutil.which("git")
    if not executable:
        return "not_installed"
    try:
        result = _run([executable, "-C", str(root), "status", "--porcelain", "--", *paths], root, 5)
    except subprocess.TimeoutExpired:
        return "unavailable"
    if result.returncode:
        return "unavailable"
    return result.stdout.strip() or "clean"


def _pipeline_interpretation(payload) -> str:
    if payload == {}:
        return "no_changes_reported"
    if not isinstance(payload, dict):
        return "unrecognized"
    recognized = {"changed deps", "changed outs", "changed params", "changed checksum", "always changed"}
    found = False
    for entries in payload.values():
        if not isinstance(entries, list):
            return "unrecognized"
        for entry in entries:
            if not isinstance(entry, dict) or not set(entry) <= recognized:
                return "unrecognized"
            found = found or any(bool(value) for value in entry.values())
    return "changes_detected" if found else "no_changes_reported"


def _data_interpretation(payload) -> str:
    if not isinstance(payload, dict):
        return "unrecognized"

    list_fields = {"not_in_cache", "not_in_remote", "untracked", "unchanged"}
    diff_fields = {"committed", "uncommitted"}
    diff_states = {"modified", "added", "deleted", "renamed", "unchanged", "unknown", "not_in_cache"}
    if not set(payload) <= list_fields | diff_fields:
        return "unrecognized"

    changed = False
    for key, value in payload.items():
        if key in list_fields:
            if not isinstance(value, list) or any(not isinstance(path, str) for path in value):
                return "unrecognized"
            changed = changed or (key != "unchanged" and bool(value))
            continue

        if not isinstance(value, dict) or not set(value) <= diff_states:
            return "unrecognized"
        for state, entries in value.items():
            if not isinstance(entries, list):
                return "unrecognized"
            if state == "renamed":
                if any(
                    not isinstance(entry, dict)
                    or set(entry) != {"old", "new"}
                    or not all(isinstance(entry[path], str) for path in ("old", "new"))
                    for entry in entries
                ):
                    return "unrecognized"
            elif any(not isinstance(path, str) for path in entries):
                return "unrecognized"
            changed = changed or (state != "unchanged" and bool(entries))

    return "changes_detected" if changed else "no_changes_reported"


def _dvc_command_status(command: list[str], root: Path, kind: str) -> dict:
    compatibility_adjustment = None
    try:
        result = _run(command, root)
        stderr = (result.stderr or "").lower()
        if (
            result.returncode
            and kind == "pipeline"
            and "--no-updates" in command
            and "--no-updates" in stderr
            and any(marker in stderr for marker in ("unrecognized", "unknown option", "invalid option"))
        ):
            command = [argument for argument in command if argument != "--no-updates"]
            result = _run(command, root)
            compatibility_adjustment = "removed_unsupported_no_updates_flag"
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": "timeout"}
    if result.returncode:
        return {"status": "failed", "reason": "command_failed", "return_code": result.returncode}
    if len(result.stdout.encode("utf-8")) > MAX_STATUS_BYTES:
        return {"status": "not_assessed", "reason": "status_output_exceeded_size_limit"}
    try:
        payload = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError):
        return {"status": "unsupported", "reason": "dvc_json_output_unrecognized"}
    if not isinstance(payload, (dict, list)):
        return {"status": "unsupported", "reason": "dvc_json_output_unrecognized"}
    interpretation = (
        _pipeline_interpretation(payload) if kind == "pipeline" else _data_interpretation(payload)
    )
    if interpretation == "unrecognized":
        return {"status": "unsupported", "reason": "dvc_json_output_unrecognized"}
    status = {
        "status": "executed",
        "interpretation": interpretation,
        "result": payload,
    }
    if compatibility_adjustment:
        status["compatibility_adjustment"] = compatibility_adjustment
    return status


class DvcDatasetLineageProvider:
    name = "dvc"
    capability = "dataset_lineage"

    def inspect(self, file: str | Path) -> dict:
        source = Path(file).expanduser().resolve()
        if not source.is_file():
            return {"error": f"Dataset file not found: {source}"}

        git = _git_snapshot(source)
        root = _dvc_root(source, git)
        result = {
            "dataset_path": str(source),
            "dataset_sha256": file_sha256(source),
            "git": git,
            "dvc": {"status": "not_detected", "metadata_files": []},
        }
        if root is None:
            return result

        metadata = _dvc_metadata(root, source)
        executable = shutil.which("dvc")
        dvc = {
            "status": "not_installed" if not executable else "not_assessed",
            "project_root": str(root),
            "metadata_files": metadata,
            "content_hashes": _dvc_content_hashes(root, source, metadata),
            "metadata_worktree_status": _git_metadata_status(git, root, metadata),
            "version": None,
            "pipeline_status": {"status": "not_assessed", "reason": "dvc_cli_not_available"},
            "data_status": {"status": "not_assessed", "reason": "dvc_cli_not_available"},
        }
        if executable:
            try:
                version_result = _run([executable, "--version"], root, 5)
            except subprocess.TimeoutExpired:
                version_result = None
            if version_result and version_result.returncode == 0:
                dvc["version"] = version_result.stdout.strip()[:200]
            dvc["pipeline_status"] = _dvc_command_status(
                [executable, "status", "--json", "--no-updates"], root,
                "pipeline",
            )
            dvc["data_status"] = _dvc_command_status(
                [executable, "data", "status", "--json", "--unchanged"], root,
                "data",
            )
            statuses = {dvc["pipeline_status"]["status"], dvc["data_status"]["status"]}
            dvc["status"] = "executed" if statuses == {"executed"} else "not_assessed"
            if dvc["status"] == "executed":
                dvc["interpretation"] = (
                    "changes_detected"
                    if any(
                        item["interpretation"] == "changes_detected"
                        for item in (dvc["pipeline_status"], dvc["data_status"])
                    )
                    else "no_changes_reported"
                )
        result["dvc"] = dvc
        return result
