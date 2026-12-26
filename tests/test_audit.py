import numpy as np
import pandas as pd

from stratum.tools.tool_audit import run_audit


def test_detects_leak_and_named_id(binary_csv):
    from stratum.session import get_artifacts
    from stratum.data.splitter import file_sha256

    result = run_audit(str(binary_csv), "target")
    kinds = {(flag["flag_type"], flag["column"]) for flag in result["flags"]}
    assert ("leakage", "leak") in kinds
    assert ("id_col", "customer_id") in kinds
    artifact = get_artifacts(result["sid"], kind="audit")[-1]
    assert result["audit_artifact_id"] == artifact["artifact_id"]
    assert artifact["metadata"]["source_sha256"] == file_sha256(binary_csv)


def test_null_threshold_and_clean_continuous_not_id(tmp_path):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "continuous": rng.normal(size=100),
        "nullable": [np.nan] * 25 + list(rng.normal(size=75)),
        "target": [0, 1] * 50,
    })
    path = tmp_path / "audit.csv"
    df.to_csv(path, index=False)
    result = run_audit(str(path), "target")
    assert any(f["flag_type"] == "null_pattern" and f["column"] == "nullable" for f in result["flags"])
    assert not any(f["flag_type"] == "id_col" and f["column"] == "continuous" for f in result["flags"])


def test_audit_detects_string_datetime_column(tmp_path):
    df = pd.DataFrame({
        "event": pd.date_range("2025-01-01", periods=20).astype(str),
        "feature": range(20),
        "target": [0, 1] * 10,
    })
    path = tmp_path / "audit_dates.csv"
    df.to_csv(path, index=False)
    result = run_audit(str(path), "target")
    assert any(f["flag_type"] == "temporal" and f["column"] == "event" for f in result["flags"])
    assert result["dataset_stats"]["datetime_columns"] == ["event"]


def test_no_audit_findings_do_not_claim_dataset_readiness(tmp_path, monkeypatch):
    import stratum.tools.tool_audit as tool_audit

    path = tmp_path / "clean.csv"
    pd.DataFrame({"feature": [1, 2, 3, 4], "target": [0, 1, 0, 1]}).to_csv(path, index=False)
    monkeypatch.setattr(tool_audit, "inspect_dataframe", lambda df, target: ([], {"rows": len(df)}))

    result = tool_audit.run_audit(str(path), "target")

    assert result["flags"] == []
    assert result["summary"] == (
        "No configured audit findings detected. This does not establish experiment validity or data suitability."
    )


def test_column_names_are_read_as_whole_words():
    import pandas as pd

    from stratum.audit import sounds_post_outcome
    from stratum.columns import id_evidence

    assert all(map(sounds_post_outcome, ("paid_date", "PaidDate", "end_status", "final_result")))
    assert not any(map(sounds_post_outcome, ("postcode", "lifetime_value", "candidate", "weekend_rate")))
    repeated = pd.Series([3, 1, 3, 2, 1, 2])
    assert all(id_evidence(name, repeated) for name in ("customer_id", "CustomerId", "Invoice No."))
    assert not any(id_evidence(name, repeated) for name in ("casino", "paid", "keyboard"))
