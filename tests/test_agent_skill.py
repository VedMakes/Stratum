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
    skill = skill_path.read_text(encoding="utf-8")
    referenced = set(re.findall(r"\bstratum_[a-z_]+\b", skill))
    registered = {item["name"] for item in ALL_TOOLS}

    assert referenced
    assert referenced <= registered
