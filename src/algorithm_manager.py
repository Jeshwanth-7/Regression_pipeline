from sklearn.linear_model import ElasticNet

from sklearn.neighbors import KNeighborsRegressor

from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge

from sklearn.tree import (
    DecisionTreeRegressor,
    ExtraTreeRegressor,
)

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)

from sklearn.neural_network import MLPRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


class AlgorithmManager:

    def elasticnet(self):

        return ElasticNet(
            alpha=0.01,
            l1_ratio=0.5,
            random_state=42,
        )

    def knn(self):

        return KNeighborsRegressor(
            n_neighbors=5,
        )

    def svr(self):

        return SVR(
            C=1.0,
            kernel="rbf",
        )

    def kernel_ridge(self):

        return KernelRidge(
            alpha=1.0,
            kernel="rbf",
        )

    def decision_tree(self):

        return DecisionTreeRegressor(
            random_state=42,
        )

    def extra_tree(self):

        return ExtraTreeRegressor(
            random_state=42,
        )

    def random_forest(self):

        return RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )

    def extra_trees(self):

        return ExtraTreesRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )

    def gradient_boosting(self):

        return GradientBoostingRegressor(
            random_state=42,
        )

    def hist_gradient_boosting(self):

        return HistGradientBoostingRegressor(
            random_state=42,
        )

    def xgboost(self):

        return XGBRegressor(
            n_estimators=100,
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        )

    def lightgbm(self):

        return LGBMRegressor(
            random_state=42,
            verbose=-1,
        )

    def catboost(self):

        return CatBoostRegressor(
            random_state=42,
            verbose=0,
        )

    def mlp(self):

        return MLPRegressor(
            hidden_layer_sizes=(100,),
            max_iter=500,
            random_state=42,
        )
