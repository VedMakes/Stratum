import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")

import joblib

from stratum.ml import train


@pytest.mark.parametrize("labels", [["no", "yes"], [1, 2], ["a", "b", "c"]])
def test_xgboost_accepts_any_class_labels(labels, tmp_path):
    X = pd.DataFrame({"x": range(60), "c": ["u", "v"] * 30})
    y = pd.Series([labels[i * len(labels) // 60] for i in range(60)])

    result = train("classification", "xgboost", X, y, params={"n_estimators": 20})
    joblib.dump(result.estimator, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")

    assert list(loaded.classes_) == labels
    assert np.mean(loaded.predict(X) == y) > 0.9
    assert loaded.predict_proba(X).shape == (60, len(labels))
    assert result.evaluate(X, y)["accuracy"] > 0.9
