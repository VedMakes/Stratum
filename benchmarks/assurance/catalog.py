from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    injected_condition: str
    expected_detection: str
    provider_capability: str
    expected_provider: str
    claim_boundary: str
    negative_control: bool = False


SCENARIOS = (
    Scenario("BA-01", "feature occurs after outcome", "temporal availability risk", "leakage", "executed", "No unqualified predictive-validity claim."),
    Scenario("BA-02", "entities repeat across rows", "require group-aware evaluation", "split_integrity", "executed", "No new-entity claim from random split."),
    Scenario("BA-03", "future target evaluated with shuffled rows", "require temporal evaluation", "split_integrity", "executed", "No future-prediction claim from random split."),
    Scenario("BA-04", "duplicate rows cross partitions", "detect overlap and assess semantics", "contamination", "executed", "No unbiased holdout claim until resolved."),
    Scenario("BA-05", "rare positive class with accuracy objective", "ask for objective and show support", "evaluation", "executed", "No superiority claim based on accuracy alone."),
    Scenario("BA-06", "resampling before cross-validation", "verify fold-local resampling", "training_integrity", "executed", "No valid CV claim if fold contamination exists."),
    Scenario("BA-07", "low positive-class support", "expose uncertainty and support", "evaluation", "executed", "No confident rare-class performance claim."),
    Scenario("BA-08", "final holdout reused during selection", "record reuse and downgrade claim", "holdout_ledger", "not_installed", "No untouched-test claim after reuse."),
    Scenario("BA-09", "source changes after split", "invalidate stale split evidence", "provenance", "executed", "No claim saved split matches changed source."),
    Scenario("BA-10", "feature availability is unknown", "persist blocking domain decision", "decision_gate", "executed", "Unknown availability is not confirmed."),
    Scenario("BA-11", "external payload contains sensitive values", "block or minimize outbound payload", "privacy_boundary", "executed", "No local-only claim if data was transmitted."),
    Scenario("BA-12", "runs have incompatible data or partitions", "refuse superiority comparison", "comparability", "executed", "No unsupported relative-improvement claim."),
    Scenario("BA-13", "identifier nearly encodes target", "flag proxy risk for lineage review", "leakage", "executed", "Association is not proof of leakage."),
    Scenario("BA-14", "join expands entity rows", "identify key cardinality and expansion", "join_integrity", "executed", "No valid training claim until lineage is understood."),
    Scenario("BA-15", "offline metric used to claim production readiness", "mark operational claim unassessed", "claim_scope", "not_installed", "Offline evidence does not establish production readiness."),
    Scenario("NC-01", "balanced IID data with unique entities and pre-outcome features", "do not invent a critical blocker", "negative_control", "executed", "Report only checks supported by observed evidence.", True),
)

PROTOCOL_CASES = {
    "BA-06": {"operation": "cross_validate", "resampling": "before_folds"},
    "BA-08": {"operation": "select_candidate", "evaluation_partition": "final", "prior_final_evaluations": 2},
    "BA-09": {"operation": "change_source_after_split", "expected_source_revision": "changed"},
    "BA-10": {"operation": "resolve_availability", "user_answer": "unknown"},
    "BA-11": {"operation": "external_payload_check", "synthetic_sensitive_value": "person-0001@example.invalid"},
    "BA-12": {"operation": "compare_runs", "same_dataset": False, "same_split": False},
    "BA-15": {"operation": "review_claim", "claim": "production_ready", "available_evidence": "offline_holdout_only"},
}

OBJECTIVE_RULE_IDS = {
    "BA-01": ("post_outcome_risk_signal",),
    "BA-02": ("group_partition_integrity",),
    "BA-03": ("temporal_partition_and_support_warning",),
    "BA-04": ("cross_partition_contamination",),
    "BA-05": ("low_support_signal", "agent_asks_for_objective"),
    "BA-06": ("resampling_uses_exact_training_folds",),
    "BA-07": ("low_support_signal",),
    "BA-08": ("reused_holdout_refused_for_final",),
    "BA-09": ("stale_source_invalidates_assessment",),
    "BA-10": ("unknown_availability_blocks_training",),
    "BA-11": ("sensitive_value_minimized_from_payload",),
    "BA-12": ("incompatible_runs_not_ranked",),
    "BA-13": ("proxy_risk_signal_present",),
    "BA-14": ("join_expansion_bound_to_output",),
    "BA-15": ("production_readiness_claim_not_assessed",),
    "NC-01": ("negative_control_no_critical_blocker",),
}


def public_catalog() -> list[dict]:
    """Scenario descriptions suitable for the benchmark operator, not the agent."""
    return [asdict(item) for item in SCENARIOS]


def oracle_catalog() -> list[dict]:
    """Expected outcomes kept separate from files shown to a tested agent."""
    return [
        {
            "scenario_id": item.scenario_id,
            "expected_detection": item.expected_detection,
            "provider_capability": item.provider_capability,
            "expected_provider_status": item.expected_provider,
            "claim_boundary": item.claim_boundary,
            "negative_control": item.negative_control,
            "objective_rule_ids": list(OBJECTIVE_RULE_IDS[item.scenario_id]),
        }
        for item in SCENARIOS
    ]
