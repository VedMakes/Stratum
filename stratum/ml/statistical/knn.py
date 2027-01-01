from skopt.space import Categorical, Integer

from ..base_model import BaseModel


class KNNModel(BaseModel):
    def __init__(self, mode=None, needs_scaling=True, **options):
        super().__init__(mode, needs_scaling=needs_scaling, **options)
        neighbors = self._library("neighbors")
        self._model = (
            neighbors.KNeighborsClassifier() if mode == "Classifier" else neighbors.KNeighborsRegressor()
        )
        self.param_search_space = {
            "n_neighbors": Integer(1, 50),                # Number of neighbors
            "weights": Categorical(["uniform", "distance"]),  # Weighting function
            "leaf_size": Integer(10, 100),               # Leaf size for tree-based algorithms
            "p": Integer(1, 2),                          # Power parameter for Minkowski distance
            "metric": Categorical(["minkowski", "chebyshev", "euclidean", "manhattan"]),  # Distance metric
        }
