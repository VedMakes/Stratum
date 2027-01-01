import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from stratum.ml.statistical.lightgbm_model import LightGBMModel


@pytest.mark.parametrize("boosting_type, bagging", [("goss", (1.0, 0)), ("gbdt", (0.8, 2))])
def test_goss_never_gets_the_bagging_it_rejects(boosting_type, bagging, capsys):
    X = pd.DataFrame({"x": range(40), "z": [i % 3 for i in range(40)]})
    y = pd.Series([i % 2 for i in range(40)])
    model = LightGBMModel(mode="Classifier")

    model.fit(X, y, params={"boosting_type": boosting_type, "subsample": 0.8, "subsample_freq": 2, "n_estimators": 5})

    used = model.final_estimator().get_params()
    assert (used["subsample"], used["subsample_freq"]) == bagging
    assert (model.get_best_params()["subsample"], model.get_best_params()["subsample_freq"]) == bagging
    assert capsys.readouterr().out == ""
