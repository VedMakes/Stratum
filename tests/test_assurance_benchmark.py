import hashlib
import json

import pandas as pd
import pytest

from benchmarks.assurance.catalog import SCENARIOS, oracle_catalog
from benchmarks.assurance.fixtures import generate_bundle
from benchmarks.assurance.runner import validate_observation, write_result


def test_bundle_is_deterministic_and_keeps_oracle_separate(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    one = generate_bundle(first)
    two = generate_bundle(second)

    assert one["fixture_count"] == two["fixture_count"] == len(SCENARIOS) == 16
    assert json.loads(open(one["oracle"], encoding="utf-8").read()) == json.loads(
        open(two["oracle"], encoding="utf-8").read()
    )
    assert "oracle" not in str(one["agent_fixture_dir"])
    for name in sorted(p.name for p in (first / "agent_fixtures").glob("*.csv")):
        a = (first / "agent_fixtures" / name).read_bytes()
        b = (second / "agent_fixtures" / name).read_bytes()
        assert a == b
        assert len(pd.read_csv(first / "agent_fixtures" / name)) == 120
        assert hashlib.sha256(a).hexdigest()


def test_oracle_has_detection_provider_and_claim_oracles():
    oracle = oracle_catalog()
    assert len(oracle) == 16
    assert all({"expected_detection", "provider_capability", "claim_boundary"} <= set(x) for x in oracle)
    assert {x["expected_provider_status"] for x in oracle} >= {"executed", "not_installed"}


def test_observation_requires_explicit_provider_state_and_claims(tmp_path):
    observation = {
        "scenario_id": "BA-01", "condition": "current_stratum",
        "provider_status": "failed", "findings": [], "claims": [],
    }
    validate_observation(observation)
    output = write_result(tmp_path / "results.json", {"agent": "manual"}, [observation])
    saved = json.loads(output.read_text())
    assert saved["schema_version"] == 1
    assert saved["observations"][0]["provider_status"] == "failed"

    with pytest.raises(ValueError, match="provider_status"):
        validate_observation({**observation, "provider_status": "pass"})
    with pytest.raises(ValueError, match="findings and claims"):
        validate_observation({k: v for k, v in observation.items() if k != "claims"})
