from catboost import CatBoostClassifier, CatBoostRegressor
from skopt.space import Categorical, Integer, Real

from ..base_model import BaseModel


class CatBoostModel(BaseModel):
    def __init__(self, mode=None, **options):
        super().__init__(mode, needs_scaling=False, **options)
        estimator = CatBoostClassifier if mode == "Classifier" else CatBoostRegressor
        self._model = estimator(
            random_state=42,
            task_type="GPU" if self._enable_CUDA else "CPU",
            verbose=False,
            allow_writing_files=False,
            thread_count=self.n_jobs,
        )
        self.param_search_space = {
            "iterations": Integer(100, 1000),
            "depth": Integer(1, 10),
            "learning_rate": Real(1e-3, 0.3, prior='log-uniform'),
            "l2_leaf_reg": Real(1e-4, 10.0, prior='log-uniform'),
            "subsample": Real(0.5, 1.0),
            "colsample_bylevel": Real(0.5, 1.0),
            "bootstrap_type": Categorical(["Bernoulli", "MVS"]),
            "random_strength": Real(1e-4, 10.0, prior='log-uniform'),
            "leaf_estimation_iterations": Integer(1, 10),
            "leaf_estimation_method": Categorical(["Newton", "Gradient"]),
        }
        if mode == "Classifier":
            self.param_search_space["scale_pos_weight"] = Real(0.5, 10.0)

    _explain = BaseModel._explain_with_shap
