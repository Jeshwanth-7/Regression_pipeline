import numpy as np

from sklearn.model_selection import cross_val_score


class CVManager:

    def __init__(
        self,
        n_splits=5,
    ):

        self.n_splits = n_splits

    def evaluate(
        self,
        model,
        X,
        y,
    ):

        cv_scores = cross_val_score(
            model,
            X,
            y,
            cv=self.n_splits,
            scoring="r2",
            n_jobs=-1,
        )

        return {
            "CV_Mean_R2": np.mean(cv_scores),
            "CV_Std_R2": np.std(cv_scores),
        }
