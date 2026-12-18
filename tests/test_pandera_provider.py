from importlib.metadata import PackageNotFoundError

import pandas as pd
import pytest

from stratum.integrations.pandera_data import PanderaDataContractProvider


def _contract(dtype="int64"):
    return {"features": ["feature"], "columns": {"feature": {"dtype": dtype}}}


def test_pandera_provider_validates_structural_contract_without_coercion():
    pytest.importorskip("pandera.pandas")
    frame = pd.DataFrame({"feature": pd.Series([1, 2], dtype="int64"), "extra": ["x", "y"]})

    result = PanderaDataContractProvider().validate(_contract(), frame)

    assert result["status"] == "executed"
    assert result["finding_status"] == "pass"
    assert result["schema_features_checked"] == ["feature"]
    assert result["rows_checked"] == 2


def test_pandera_failure_is_value_free_and_not_reported_as_pass():
    pytest.importorskip("pandera.pandas")
    private_value = "private-row-value-7f12"
    frame = pd.DataFrame({"feature": [private_value]})

    result = PanderaDataContractProvider().validate(_contract("int64"), frame)

    assert result["status"] == "executed"
    assert result["finding_status"] == "warning"
    assert result["issues"][0]["failure_count"] == 1
    assert private_value not in repr(result)


def test_missing_provider_is_not_assessed_not_pass(monkeypatch):
    import stratum.integrations.pandera_data as module

    def missing(distribution):
        raise PackageNotFoundError(distribution)

    monkeypatch.setattr(module, "version", missing)
    result = PanderaDataContractProvider().validate(_contract(), pd.DataFrame({"feature": [1]}))

    assert result["status"] == "not_installed"
    assert result["finding_status"] == "not_assessed"


def test_invalid_saved_dtype_is_misconfigured_without_escaping_provider_boundary():
    pytest.importorskip("pandera.pandas")
    result = PanderaDataContractProvider().validate(
        _contract("not-a-real-dtype"), pd.DataFrame({"feature": [1]}),
    )

    assert result["status"] == "misconfigured"
    assert result["finding_status"] == "not_assessed"
    assert result["detail"] == "TypeError"
