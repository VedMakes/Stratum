from skopt.space import Categorical, Integer, Real

from ..base_model import BaseModel


class LogRegModel(BaseModel):
    def __init__(self, mode=None, needs_scaling=True, **options):
        super().__init__(mode, needs_scaling=needs_scaling, **options)
        if mode == "Regressor":
            raise ValueError("LogRegModel is designed for classification tasks only.")
        settings = {} if self._enable_CUDA else {"random_state": 42, "solver": "lbfgs"}
        self._model = self._library("linear_model").LogisticRegression(**settings)

        if self._enable_CUDA:
            self.param_search_space = {
                "C": Real(1e-4, 1e2, prior='log-uniform'),
                "max_iter": Integer(100, 1000),
                "tol": Real(1e-4, 1e-2),
            }
        else:
            # scikit-learn 1.10 renamed the regularization setting: alpha = 1 / C.
            strength = (
                {"alpha": Real(1e-2, 1e4, prior='log-uniform')} if "alpha" in self._parameter_names()
                else {"C": Real(1e-4, 1e2, prior='log-uniform')}
            )
            self.param_search_space = {
                **strength,
                "l1_ratio": Categorical([0.0, 1.0]),  # 0 is L2, 1 is L1 (drops weak features)
                "max_iter": Integer(100, 1000),  # Maximum number of iterations
                "tol": Real(1e-4, 1e-2),  # Tolerance for stopping criteria
            }

    def _resolve_params(self, params):
        params = super()._resolve_params(params)
        if params.get("l1_ratio") and "solver" not in params:
            params["solver"] = "saga"  # The only solver for every L1 mix and any number of classes.
        return params

    def _explain(self):
        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns

        coefficients = self.final_estimator().coef_
        table = pd.DataFrame(
            coefficients, columns=self.feature_names(), index=[f"Class {i}" for i in range(len(coefficients))]
        )
        plt.figure(figsize=(10, 6))
        sns.heatmap(table, annot=True, cmap="coolwarm")
        plt.title("Logistic Regression Coefficients")
        plt.show()
        return table
