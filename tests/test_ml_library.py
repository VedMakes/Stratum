"""The library used directly: every model on mixed columns, and voting between fitted models."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from stratum.ml import Ensemble, train
from stratum.ml.registry import MODEL_SPECS, available_models

FAST = {"random_forest": {"n_estimators": 20}, "xgboost": {"n_estimators": 20},
        "lightgbm": {"n_estimators": 20}, "catboost": {"iterations": 20}}
OPTIONAL = {"xgboost", "lightgbm", "catboost"}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "city": rng.choice(["x", "y", "z"], 200)})
    signal = X["a"] * 2 + (X["city"] == "x") + rng.normal(scale=.3, size=200)
    return X, signal, pd.Series(np.where(signal > .3, "yes", "no"))


def fitted(name, X, y, task="classification"):
    if name in OPTIONAL:
        pytest.importorskip(name)
    return train(task, name, X[:150], y[:150], params=FAST.get(name, {}), verbose=0)


@pytest.mark.parametrize(("task", "name"), [(t, n) for t in ("classification", "regression") for n in available_models(t)])
def test_every_model_learns_from_mixed_columns(data, task, name):
    X, number, label = data
    y = label if task == "classification" else number
    model = fitted(name, X, y, task)
    predicted = np.asarray(model.predict(X[150:])).ravel()
    if task == "classification":
        assert set(predicted) <= {"yes", "no"}
        assert (predicted == y[150:]).mean() > .75
    else:
        assert np.corrcoef(predicted.astype(float), y[150:])[0, 1] > .75
    assert name in MODEL_SPECS


@pytest.fixture(scope="module")
def models(data):
    X, _, label = data
    return [fitted(name, X, label) for name in ("random_forest", "logistic_regression", "knn")]


def ensemble(models, data, **options):
    X, _, label = data
    return Ensemble(models, X[:150], X[150:], label[:150], label[150:], **options)


@pytest.mark.parametrize("strategy", ["hard", "soft", "stacking"])
def test_each_voting_strategy_predicts_labels(models, data, strategy):
    X, _, label = data
    voted = ensemble(models, data).ensemble_manual(strategy)
    assert voted.score() == (voted.predict(X[150:]) == label[150:].to_numpy()).mean() > .75
    if strategy != "hard":
        assert np.allclose(voted.predict_proba(X[150:]).sum(axis=1), 1)


def test_auto_search_keeps_the_best_candidate_in_either_direction(models, data):
    best = ensemble(models, data).ensemble_auto()
    assert best.best_score == max(item.score for item in best.candidates_)
    assert best.summary()["selected_models"]

    def loss(y_true, y_pred, y_proba=None):
        return log_loss(y_true, y_proba, labels=["no", "yes"])

    least = ensemble(models, data, loss_function=loss, scorer_response="proba").ensemble_auto()
    assert least.best_score == min(item.score for item in least.candidates_)
    assert least.best_strategy != "hard"


def test_choosing_a_strategy_by_hand_replaces_the_earlier_search(models, data):
    voted = ensemble(models, data).ensemble_auto()
    voted.ensemble_manual("hard")
    assert [item["strategy"] for item in voted.summary()["top_candidates"]] == ["hard"]


def test_a_gpu_model_is_recognised_wherever_it_is_wrapped(models, data):
    voted = ensemble(models, data)
    assert not voted._contains_cuda_model(models)

    class Wrapper:
        def __init__(self, **values):
            self.__dict__.update(values)

    inner = Wrapper(_enable_CUDA=True, _cuda_inverse_target_map={1: "yes", 0: "no"})
    for model in (inner, Wrapper(model=inner), Wrapper(_best_model=inner)):
        assert voted._contains_cuda_model([model])
        assert list(voted._model_classes(model, None)) == ["no", "yes"]


@pytest.mark.parametrize("problem", ["no models", "unknown strategy", "no data"])
def test_ensemble_explains_what_is_missing(models, data, problem):
    X, _, label = data
    with pytest.raises(ValueError):
        if problem == "no models":
            ensemble([], data).ensemble_auto()
        elif problem == "unknown strategy":
            ensemble(models, data).ensemble_auto("loudest")
        else:
            Ensemble(models).ensemble_auto()
