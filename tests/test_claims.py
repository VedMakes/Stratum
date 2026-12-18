from stratum.claims import build_claim_register
from stratum.tools.tool_report import run_report
from stratum.session import create_session


def _report():
    return {
        "sid": "sid_claims",
        "best_model": "model_b",
        "runs": [
            {
                "model_id": "model_a", "model": "logistic", "dataset_sha256": "data-1",
                "split_id": "split-1", "target": "outcome", "metric": "accuracy",
                "baseline_comparison": None,
                "change_from_previous": None,
            },
            {
                "model_id": "model_b", "model": "tree", "dataset_sha256": "data-1",
                "split_id": "split-1", "target": "outcome", "metric": "accuracy",
                "baseline_comparison": {
                    "metric": "accuracy", "direction": "maximize", "model_score": .8,
                    "baseline_score": .6, "improvement": .2,
                },
                "change_from_previous": {
                    "previous_model_id": "model_a", "metric_comparable": True,
                    "metric": "accuracy", "metric_delta": .1,
                },
            },
        ],
        "evaluation_uses": [
            {
                "use_id": "eval-a", "model_id": "model_a", "purpose": "selection",
                "status": "completed", "dataset_fingerprint": "data-1", "split_id": "split-1",
                "evaluation_fingerprint": "rows-1", "target_column": "outcome",
            },
            {
                "use_id": "eval-b", "model_id": "model_b", "purpose": "selection",
                "status": "completed", "dataset_fingerprint": "data-1", "split_id": "split-1",
                "evaluation_fingerprint": "rows-1", "target_column": "outcome",
            },
        ],
        "diagnostics": {},
    }


def test_claims_are_scoped_to_matching_completed_evaluation_records():
    report = _report()

    claims = {item["claim_type"]: item for item in build_claim_register(report)}

    assert claims["baseline_improvement"]["status"] == "supported_within_scope"
    assert claims["baseline_improvement"]["evidence_refs"] == ["model_b", "eval-b"]
    assert claims["baseline_improvement"]["scope"]["split_id"] == "split-1"
    assert claims["model_comparison"]["status"] == "supported_within_scope"
    assert claims["model_comparison"]["evidence_refs"] == [
        "model_a", "model_b", "eval-a", "eval-b",
    ]
    assert claims["generalization"]["status"] == "not_assessed"
    assert claims["temporal_validity"]["status"] == "not_assessed"
    assert claims["production_readiness"]["status"] == "not_assessed"
    assert claims["causal_effect"]["status"] == "not_applicable"


def test_claims_do_not_pass_when_evaluation_scope_is_mismatched():
    report = _report()
    report["evaluation_uses"][1]["split_id"] = "different-split"

    claims = {item["claim_type"]: item for item in build_claim_register(report)}

    assert claims["baseline_improvement"]["status"] == "not_assessed"
    assert claims["model_comparison"]["status"] == "not_assessed"


def test_missing_provenance_fields_cannot_support_a_claim():
    report = _report()
    report["runs"][1]["dataset_sha256"] = None
    report["runs"][1]["split_id"] = None

    claims = {item["claim_type"]: item for item in build_claim_register(report)}

    assert claims["baseline_improvement"]["status"] == "not_assessed"


def test_claims_require_evaluation_ledger_target_to_match_run_target():
    report = _report()
    report["evaluation_uses"][1]["target_column"] = "different_outcome"

    claims = {item["claim_type"]: item for item in build_claim_register(report)}

    assert claims["baseline_improvement"]["status"] == "not_assessed"
    assert claims["model_comparison"]["status"] == "not_assessed"


def test_non_improvement_is_unsupported_and_claim_ids_are_stable():
    report = _report()
    report["runs"][1]["baseline_comparison"]["improvement"] = 0
    report["runs"][1]["baseline_comparison"]["model_score"] = .6

    claims_a = build_claim_register(report)
    claims_b = build_claim_register(report)

    assert claims_a[0]["status"] == "unsupported"
    assert claims_a == claims_b


def test_report_includes_typed_claim_register(tmp_path):
    sid = create_session(str(tmp_path / "data.csv"), "target")

    report = run_report(sid=sid)

    claim_types = {item["claim_type"] for item in report["claim_register"]}
    assert claim_types == {
        "baseline_improvement", "model_comparison", "generalization",
        "subgroup_performance", "temporal_validity", "causal_effect",
        "production_readiness",
    }
    assert all(item["sid"] == sid for item in report["claim_register"])
