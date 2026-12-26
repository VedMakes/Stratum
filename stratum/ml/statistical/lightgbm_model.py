from lightgbm import LGBMClassifier, LGBMRegressor
from skopt.space import Categorical, Integer, Real

from ..base_model import BaseModel


class LightGBMModel(BaseModel):
    handles_categories = True

    def __init__(self, mode=None, **options):
        super().__init__(mode, needs_scaling=False, **options)
        estimator = LGBMClassifier if mode == "Classifier" else LGBMRegressor
        self._model = estimator(
            random_state=42,
            device="gpu" if self._enable_CUDA else "cpu",
            verbosity=-1,
            n_jobs=self.n_jobs,
        )
        self.param_search_space = {
            "n_estimators": Integer(100, 1000),
            "max_depth": Integer(-1, 15),  # -1 means no limit
            "learning_rate": Real(1e-3, 0.3, prior='log-uniform'),  # Step size shrinkage
            "num_leaves": Integer(20, 300),  # More leaves = more complex
            "min_child_samples": Integer(5, 100),  # Minimum data in leaf
            "subsample": Real(0.5, 1.0),  # Bagging fraction
            "subsample_freq": Integer(1, 10),  # Bagging every k iterations
            "colsample_bytree": Real(0.5, 1.0),  # Feature fraction
            "reg_alpha": Real(1e-4, 10.0, prior='log-uniform'),  # L1 regularization
            "reg_lambda": Real(1e-4, 10.0, prior='log-uniform'),  # L2 regularization
            "boosting_type": Categorical(["gbdt", "dart", "goss"]),
        }
        if mode == "Classifier":
            self.param_search_space["scale_pos_weight"] = Real(0.5, 10.0)

    def _resolve_params(self, params):
        params = super()._resolve_params(params)
        if params.get("boosting_type") == "goss":  # GOSS picks its own rows and rejects bagging.
            params.update(subsample=1.0, subsample_freq=0)
        return params

    _explain = BaseModel._explain_with_shap
