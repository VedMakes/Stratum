import numpy as np
from skopt.space import Categorical, Real

from ..base_model import BaseModel


class SVMModel(BaseModel):
    def __init__(self, mode=None, needs_scaling=True, proba=False, **options):
        super().__init__(mode, needs_scaling=needs_scaling, **options)
        if proba and mode == "Regressor":
            raise ValueError("Probability estimates are not supported for SVM Regressor.")
        if proba and self._enable_CUDA:
            raise ValueError("cuML SVC does not expose sklearn-style probability estimates.")
        svm = self._library("svm")
        if mode == "Regressor":
            self._model = svm.SVR()
        else:
            self._model = svm.SVC(**({} if self._enable_CUDA else {"random_state": 42, "probability": proba}))

        self.param_search_space = {
            "C": Real(1e-3, 1e3, prior="log-uniform"),
            "kernel": Categorical(["linear", "rbf", "poly", "sigmoid"]),
            "gamma": Categorical(["scale", "auto"]),
            "degree": Categorical([2, 3, 4]),
            "coef0": Real(0.0, 5.0),
            "shrinking": Categorical([True, False]),
        }
        if mode == "Classifier":
            self.param_search_space["class_weight"] = Categorical([None, "balanced"])
        if mode == "Regressor":
            self.param_search_space["epsilon"] = Real(1e-3, 1.0, prior="log-uniform")

    def _resolve_params(self, params):
        params = super()._resolve_params(params)
        if params.get("kernel") != "poly":
            params.pop("degree", None)
        if params.get("kernel") not in {"poly", "sigmoid"}:
            params.pop("coef0", None)
        return params

    def _explain(self, sample_fraction=0.2, max_samples=1000, n_repeats=10):
        importances = super()._explain(sample_fraction, max_samples, n_repeats)
        if self._mode == "Classifier":
            import matplotlib.pyplot as plt
            import seaborn as sns

            X, _ = self._importance_sample(sample_fraction, max_samples)
            plt.figure(figsize=(8, 4))
            sns.histplot(np.ravel(self._best_model.decision_function(X)), kde=True)
            plt.title("SVM Decision Scores")
            plt.tight_layout()
            plt.show()
        return importances
