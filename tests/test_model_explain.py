import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
pytest.importorskip("seaborn")

from stratum.ml import train


@pytest.mark.parametrize("model", ["knn", "svm"])
def test_explain_plots_permutation_importance(model):
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 3)), columns=["a", "b", "c"])
    result = train("classification", model, X, (X["a"] > 0).astype(int), tune=False)
    assert result.explain() is not None
