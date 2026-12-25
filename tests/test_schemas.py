import json
from dataclasses import MISSING, fields

from stratum.assurance import ExperimentSpec
from stratum.schemas import ALL_TOOLS


def test_schemas_are_compressed():
    encoded = json.dumps(ALL_TOOLS)
    assert len(ALL_TOOLS) == 36
    assert len(encoded) / 4 < 8500


def test_lineage_tool_is_registered_and_explicit_about_optional_dvc():
    from stratum.mcp_server import HANDLERS

    schema = next(tool for tool in ALL_TOOLS if tool["name"] == "stratum_lineage")
    assert schema["inputSchema"]["required"] == ["file"]
    assert "not assessed" in schema["description"]
    assert "stratum_lineage" in HANDLERS


def test_split_and_train_schemas_expose_saved_split_workflow():
    schemas = {tool["name"]: tool for tool in ALL_TOOLS}
    split_properties = schemas["stratum_split"]["inputSchema"]["properties"]
    train_properties = schemas["stratum_train"]["inputSchema"]["properties"]
    assert {"group_col", "split_col", "gap_rows", "seed"} <= set(split_properties)
    assert "split_id" in train_properties
    assert {"metric", "metric_direction"} <= set(train_properties)
    assert {"search_space", "n_trials", "timeout"} <= set(train_properties)


def test_final_validation_requires_candidate_freeze_and_declares_its_purpose():
    schemas = {tool["name"]: tool for tool in ALL_TOOLS}
    assert "purpose" in schemas["stratum_validate"]["inputSchema"]["properties"]
    assert schemas["stratum_freeze_candidate"]["inputSchema"]["required"] == ["model_id"]


def test_stability_schema_exposes_reproducible_repeats():
    schema = next(tool for tool in ALL_TOOLS if tool["name"] == "stratum_stability")
    properties = schema["inputSchema"]["properties"]
    assert {"folds", "repeats", "seed", "metric"} <= set(properties)


def test_group_evaluation_schema_requires_selected_group_column():
    schema = next(tool for tool in ALL_TOOLS if tool["name"] == "stratum_group_evaluation")
    assert schema["inputSchema"]["required"] == ["model_id", "file", "group_col"]
    assert "min_support" in schema["inputSchema"]["properties"]


def test_drift_schemas_expose_monitoring_thresholds():
    schemas = {tool["name"]: tool for tool in ALL_TOOLS}
    for name in ("stratum_drift", "stratum_drift_current"):
        properties = schemas[name]["inputSchema"]["properties"]
        assert {"psi_mild_threshold", "psi_significant_threshold", "psi_high_threshold", "p_value_threshold"} <= set(properties)


def test_profile_schema_can_capture_concise_local_question_context():
    schema = next(tool for tool in ALL_TOOLS if tool["name"] == "stratum_profile")
    assert "goal" in schema["inputSchema"]["properties"]
    assert "conversation transcript" in schema["description"]


def test_assurance_plan_guides_accuracy_objectives_under_class_imbalance():
    schema = next(tool for tool in ALL_TOOLS if tool["name"] == "stratum_assurance_plan")
    description = schema["description"]
    assert "balanced_accuracy" in description
    assert "majority-class baseline" in description
    assert "per-class support" in description
    assert "ask about error costs" in description
    assert "do not affirm accuracy as suitable" in description
    assert "installed scikit-learn scorer name" in description


def test_assurance_plan_schema_matches_experiment_spec():
    spec = next(
        tool for tool in ALL_TOOLS if tool["name"] == "stratum_assurance_plan"
    )["inputSchema"]["properties"]["spec"]
    server_filled = {"sid", "dataset_fingerprint"}
    assert set(spec["properties"]) == {f.name for f in fields(ExperimentSpec)} - server_filled
    assert set(spec["required"]) == {
        f.name for f in fields(ExperimentSpec) if f.default is MISSING
    } - server_filled - {"experiment_id", "version"}
