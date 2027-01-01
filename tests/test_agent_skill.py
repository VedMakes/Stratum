import re
from pathlib import Path

from stratum.schemas import ALL_TOOLS


def test_agent_skill_references_only_registered_mcp_tools():
    skill_path = (
        Path(__file__).resolve().parents[1]
        / "skills"
        / "stratum-ml-workflow"
        / "SKILL.md"
    )
    skill = " ".join(skill_path.read_text(encoding="utf-8").split())
    referenced = set(re.findall(r"\bstratum_[a-z_]+\b", skill))
    registered = {item["name"] for item in ALL_TOOLS}

    assert referenced
    assert referenced <= registered


def test_agent_skill_preserves_temporal_validation_and_stability_protocol():
    skill_path = (
        Path(__file__).resolve().parents[1]
        / "skills"
        / "stratum-ml-workflow"
        / "SKILL.md"
    )
    skill = " ".join(skill_path.read_text(encoding="utf-8").split())

    assert 'strategy="time_series"' in skill
    assert "Never infer this plan from a temporal outer split" in skill
    assert "A source-order index is not a timestamp" in skill
    assert "saved training partition only" in skill
    assert "saved model-selection metric" in skill
