from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from skopt.space import Categorical, Integer, Real

from ..base_model import BaseModel


class MultiRegModel(BaseModel):
    def __init__(self, mode=None, needs_scaling=True, supports_cuda=False, **options):
        if supports_cuda:
            raise ValueError("MultiRegModel does not yet support an all-GPU cuML pipeline.")
        super().__init__(mode, needs_scaling=needs_scaling, **options)
        if mode == "Classifier":
            raise ValueError("MultiRegModel is designed for regression tasks only.")
        self._model = Pipeline([
            ("poly", PolynomialFeatures(degree=2)),
            ("regressor", ElasticNet(random_state=42, max_iter=10000)),
        ])
        self.param_search_space = {
            "poly__degree": Integer(1, 5),  # Degree of polynomial features
            "regressor__alpha": Real(1e-4, 10.0, prior="log-uniform"),  # Regularization strength
            "regressor__l1_ratio": Real(0.0, 1.0),  # Mix between Lasso (1.0) and Ridge (0.0)
            "regressor__fit_intercept": Categorical([True, False]),  # Whether to calculate the intercept for this model
        }

    def _explain(self):
        import matplotlib.pyplot as plt
        import pandas as pd

        steps = self.final_estimator().named_steps
        names = steps["poly"].get_feature_names_out(self.feature_names())
        coefficients = pd.Series(steps["regressor"].coef_, index=names)
        plt.figure(figsize=(10, 5))
        plt.barh(coefficients.index, coefficients, color="skyblue")
        plt.title("Feature Importance (Coefficients)")
        plt.xlabel("Coefficient Value")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()
        return coefficients
