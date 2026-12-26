import numpy as np
from skopt.space import Integer, Real
from xgboost import XGBClassifier, XGBRegressor

from ..base_model import BaseModel


class LabelXGBClassifier(XGBClassifier):
    """XGBoost only accepts classes numbered from 0; this accepts any labels, like other classifiers."""

    _labels = None

    def fit(self, X, y, **options):
        self._labels = None  # XGBoost's own fit checks y against classes_.
        labels, codes = np.unique(np.asarray(y), return_inverse=True)
        super().fit(X, codes, **options)
        self._labels = labels
        return self

    def predict(self, X, **options):
        predicted = super().predict(X, **options)
        return predicted if options.get("output_margin") else self.classes_[predicted]

    @property
    def classes_(self):
        return super().classes_ if self._labels is None else self._labels


class XGBoostModel(BaseModel):
    handles_categories = True

    def __init__(self, mode=None, **options):
        super().__init__(mode, needs_scaling=False, **options)
        # GPU targets are already numbered by BaseModel.
        classifier = XGBClassifier if self._enable_CUDA else LabelXGBClassifier
        estimator = classifier if mode == "Classifier" else XGBRegressor
        self._model = estimator(
            random_state=42,
            enable_categorical=True,
            device="cuda" if self._enable_CUDA else "cpu",
            tree_method="hist",
            n_jobs=self.n_jobs,
        )
        self.param_search_space = {
            "n_estimators": Integer(100, 1000),          # Number of trees
            "max_depth": Integer(3, 15),                 # Tree depth
            "learning_rate": Real(1e-3, 0.3, prior = 'log-uniform'),  # Step size shrinkage
            "subsample": Real(0.3, 1.0),                 # Row sampling
            "colsample_bytree": Real(0.3, 1.0),          # Column sampling
            "colsample_bylevel": Real(0.3, 1.0),         # Column sampling per tree level
            "colsample_bynode": Real(0.3, 1.0),          # Column sampling per node
            "reg_alpha": Real(1e-4, 10.0, prior = 'log-uniform'),     # L1 regularization
            "reg_lambda": Real(1e-4, 10.0, prior = 'log-uniform'),    # L2 regularization
            "gamma": Real(0.0, 20.0),                    # Minimum loss reduction
            "min_child_weight": Integer(1, 20),          # Minimum sum of instance weight
        }
        if mode == "Classifier":
            self.param_search_space.update({
                "max_delta_step": Integer(0, 10),
                "scale_pos_weight": Real(0.5, 10.0),
            })

    _explain = BaseModel._explain_with_shap
