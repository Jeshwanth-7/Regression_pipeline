from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_regression,
    mutual_info_regression,
    SelectFromModel,
    RFE,
    RFECV,
)

from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import numpy as np


class SelectorManager:

    def __init__(self):
        pass

    def no_selection(self, X_train, X_test):

        return X_train, X_test

    def variance_selection(
        self,
        X_train,
        X_test,
        threshold,
    ):

        selector = VarianceThreshold(
            threshold=threshold,
        )

        X_train_selected = selector.fit_transform(X_train)

        X_test_selected = selector.transform(X_test)

        return (
            X_train_selected,
            X_test_selected,
        )

    def kbest_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        k = min(
            k,
            X_train.shape[1],
        )

        selector = SelectKBest(
            score_func=f_regression,
            k=k,
        )

        X_train_selected = selector.fit_transform(
            X_train,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test,
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def mi_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        k = min(
            k,
            X_train.shape[1],
        )

        selector = SelectKBest(
            score_func=mutual_info_regression,
            k=k,
        )

        X_train_selected = selector.fit_transform(
            X_train,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test,
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def variance_kbest_selection(
        self,
        X_train,
        X_test,
        y_train,
        threshold,
        k,
    ):

        variance = VarianceThreshold(
            threshold=threshold,
        )

        X_train_var = variance.fit_transform(X_train)

        X_test_var = variance.transform(X_test)

        k = min(
            k,
            X_train_var.shape[1],
        )

        selector = SelectKBest(
            score_func=f_regression,
            k=k,
        )

        X_train_selected = selector.fit_transform(
            X_train_var,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test_var,
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def variance_mi_selection(
        self,
        X_train,
        X_test,
        y_train,
        threshold,
        k,
    ):

        variance = VarianceThreshold(
            threshold=threshold,
        )

        X_train_var = variance.fit_transform(X_train)

        X_test_var = variance.transform(X_test)

        k = min(
            k,
            X_train_var.shape[1],
        )

        selector = SelectKBest(
            score_func=mutual_info_regression,
            k=k,
        )

        X_train_selected = selector.fit_transform(
            X_train_var,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test_var,
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def correlation_selection(
        self,
        X_train,
        X_test,
        threshold=0.95,
    ):

        corr_matrix = X_train.corr().abs()

        upper = corr_matrix.where(
            np.triu(
                np.ones(corr_matrix.shape),
                k=1,
            ).astype(bool)
        )

        drop_cols = [
            column for column in upper.columns if any(upper[column] > threshold)
        ]

        X_train_selected = X_train.drop(
            columns=drop_cols,
            errors="ignore",
        )

        X_test_selected = X_test.drop(
            columns=drop_cols,
            errors="ignore",
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def lasso_selection(
        self,
        X_train,
        X_test,
        y_train,
    ):

        selector = SelectFromModel(
            Lasso(
                alpha=0.001,
                random_state=42,
            )
        )

        X_train_selected = selector.fit_transform(
            X_train,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test,
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def rf_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(
            X_train,
            y_train,
        )

        importance = model.feature_importances_

        k = min(k, len(importance))

        indices = np.argsort(importance)[::-1][:k]

        X_train_selected = X_train.iloc[:, indices]

        X_test_selected = X_test.iloc[:, indices]

        return (
            X_train_selected,
            X_test_selected,
        )

    def xgb_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        model = XGBRegressor(
            n_estimators=100,
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        )

        model.fit(
            X_train,
            y_train,
        )

        importance = model.feature_importances_

        k = min(k, len(importance))

        indices = np.argsort(importance)[::-1][:k]

        X_train_selected = X_train.iloc[:, indices]

        X_test_selected = X_test.iloc[:, indices]

        return (
            X_train_selected,
            X_test_selected,
        )

    def lgbm_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        model = LGBMRegressor(
            random_state=42,
            verbose=-1,
        )

        model.fit(
            X_train,
            y_train,
        )

        importance = model.feature_importances_

        k = min(k, len(importance))

        indices = np.argsort(importance)[::-1][:k]

        X_train_selected = X_train.iloc[:, indices]

        X_test_selected = X_test.iloc[:, indices]

        return (
            X_train_selected,
            X_test_selected,
        )

    def cat_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        model = CatBoostRegressor(
            random_state=42,
            verbose=0,
        )

        model.fit(
            X_train,
            y_train,
        )

        importance = model.feature_importances_

        k = min(k, len(importance))

        indices = np.argsort(importance)[::-1][:k]

        X_train_selected = X_train.iloc[:, indices]

        X_test_selected = X_test.iloc[:, indices]

        return (
            X_train_selected,
            X_test_selected,
        )

    def rfe_selection(
        self,
        X_train,
        X_test,
        y_train,
        k,
    ):

        k = min(
            k,
            X_train.shape[1],
        )

        estimator = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )

        selector = RFE(
            estimator=estimator,
            n_features_to_select=k,
            step=100,
        )

        X_train_selected = selector.fit_transform(
            X_train,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test,
        )

        return (
            X_train_selected,
            X_test_selected,
        )

    def rfecv_selection(
        self,
        X_train,
        X_test,
        y_train,
    ):

        estimator = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )

        selector = RFECV(
            estimator=estimator,
            step=100,
            cv=3,
            scoring="r2",
            n_jobs=-1,
        )

        X_train_selected = selector.fit_transform(
            X_train,
            y_train,
        )

        X_test_selected = selector.transform(
            X_test,
        )

        return (
            X_train_selected,
            X_test_selected,
        )
