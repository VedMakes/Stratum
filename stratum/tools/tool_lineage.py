from __future__ import annotations

from pathlib import Path

from ..common import json_safe
from ..integrations.dvc_lineage import DvcDatasetLineageProvider
from ..session import get_session, get_session_by_file, save_artifact


def run_lineage(file: str, sid: str | None = None) -> dict:
    source = Path(file).expanduser().resolve()
    session = get_session(sid) if sid else get_session_by_file(str(source))
    if session is None:
        return {"error": "Session not found. Profile the dataset first or pass its session ID."}
    if Path(session.get("dataset_path") or "").expanduser().resolve() != source:
        return {"error": "CSV path does not match this session's dataset."}

    result = DvcDatasetLineageProvider().inspect(source)
    if "error" in result:
        return result
    artifact_id = save_artifact(
        session["sid"], "repository_lineage", str(source),
        metadata={**result, "lineage_schema_version": 1},
    )
    return json_safe({**result, "sid": session["sid"], "artifact_id": artifact_id})
