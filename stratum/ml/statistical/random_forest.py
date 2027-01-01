import warnings

from skopt.space import Categorical, Integer

from ..base_model import BaseModel


class RandomForestModel(BaseModel):
    def __init__(self, mode=None, **options):
        super().__init__(mode, needs_scaling=False, **options)
        ensemble = self._library("ensemble")
        estimator = ensemble.RandomForestClassifier if mode == "Classifier" else ensemble.RandomForestRegressor
        settings = {} if self._enable_CUDA else {"n_jobs": self.n_jobs}
        self._model = estimator(random_state=42, **settings)
        self.param_search_space = {
            "n_estimators": Integer(100, 1000),          # Number of trees
            "max_depth": Integer(3, 15),                 # Tree depth
            "min_samples_split": Integer(2, 20),         # Minimum samples to split an internal node
            "min_samples_leaf": Integer(1, 20),          # Minimum samples at a leaf node
            "max_features": Categorical(["sqrt", "log2", None]),  # Number of features to consider for the best split
            "bootstrap": Categorical([True, False]),      # Whether bootstrap samples are used when building trees
            "criterion": Categorical(["gini", "entropy", "log_loss"]) if mode == "Classifier" else Categorical(["squared_error", "absolute_error"]),  # Function to measure the quality of a split
            "verbose": 0,
            "max_leaf_nodes" : Integer(10, 100),  # Maximum number of leaf nodes
        }
        if mode == "Classifier":
            self.param_search_space["class_weight"] = Categorical([None, "balanced"])

    def _explain(self):
        import matplotlib.pyplot as plt
        import pandas as pd

        X, y, forest = self.train_X, self.train_y, self.final_estimator()
        importances = pd.Series(
            forest.feature_importances_, index=self.feature_names()
        ).sort_values(ascending=False)
        importances.plot(kind="bar", figsize=(12, 6), title="Feature Importances")
        plt.ylabel("Importance Score")
        plt.tight_layout()
        plt.show()

        try:
            from dtreeviz.trees import dtreeviz

            dtreeviz(
                forest.estimators_[0], self.transform_features(X), y,
                target_name="label" if self._mode == "Classifier" else "value",
                feature_names=self.feature_names(),
                class_names=list(forest.classes_) if self._mode == "Classifier" else None,
            ).view()
        except Exception as exc:
            warnings.warn(f"Tree visualization skipped: {exc}", UserWarning)
        return importances
