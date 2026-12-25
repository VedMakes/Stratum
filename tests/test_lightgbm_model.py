import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from optuna.trial import FixedTrial

from stratum.ml.statistical.lightgbm_model import LightGBMModel


def _fixed_trial(boosting_type, **overrides):
    params = {
        "boosting_type": boosting_type,
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "num_leaves": 20,
        "min_child_samples": 5,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 0.1,
        "scale_pos_weight": 1.0,
        **overrides,
    }
    if boosting_type != "goss":
        params.update({"subsample": 0.8, "subsample_freq": 2})
    return FixedTrial(params)


def test_goss_trial_disables_incompatible_bagging_and_fits(capsys):
    model = LightGBMModel(mode="Classifier")
    trial = _fixed_trial("goss")

    params = model._sample_params(trial)

    assert params["boosting_type"] == "goss"
    assert params["subsample"] == 1.0
    assert params["subsample_freq"] == 0
    assert "subsample" not in trial.params
    assert "subsample_freq" not in trial.params

    X = pd.DataFrame({"x": range(40), "z": [i % 3 for i in range(40)]})
    y = pd.Series([i % 2 for i in range(40)])
    model._build_model(params).fit(X, y)
    assert capsys.readouterr().out == ""


def test_non_goss_trials_still_sample_bagging():
    model = LightGBMModel(mode="Classifier")
    trial = _fixed_trial("gbdt")

    params = model._sample_params(trial)

    assert params["subsample"] == 0.8
    assert params["subsample_freq"] == 2
