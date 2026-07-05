import os
import joblib
import pandas as pd


class FeatureSetBuilder:

    def __init__(self, feature_sets):

        self.feature_sets = feature_sets

        self.feature_path = "artifacts/features"

        self.feature_set_path = "artifacts/feature_sets"

        os.makedirs(
            self.feature_set_path,
            exist_ok=True,
        )

    def load_feature(self, filename):

        return joblib.load(
            f"{self.feature_path}/{filename}"
        )

    def build_feature_set(self, feature_set_name):

        feature_names = feature_set_name.split("+")

        dfs = []

        for feature in feature_names:

            df = self.load_feature(
                f"{feature}.pkl"
            )

            dfs.append(df)

        final_df = pd.concat(
            dfs,
            axis=1,
        )

        # NaN Safety Check
        if final_df.isnull().values.any():

            nan_count = final_df.isnull().sum().sum()

            nan_columns = final_df.columns[
                final_df.isnull().any()
            ].tolist()

            raise ValueError(
                f"\nNaN values found in feature set '{feature_set_name}'\n"
                f"NaN Count : {nan_count}\n"
                f"Columns : {nan_columns[:10]}"
            )

        print(
            f"{feature_set_name} | "
            f"Rows: {final_df.shape[0]} | "
            f"Cols: {final_df.shape[1]}"
        )

        return final_df

    def save_feature_set(
        self,
        feature_set_name,
        feature_df,
    ):

        joblib.dump(
            feature_df,
            f"{self.feature_set_path}/{feature_set_name}.pkl",
        )

    def save_feature_columns(
        self,
        feature_set_name,
        feature_df,
    ):

        joblib.dump(
            feature_df.columns.tolist(),
            f"{self.feature_set_path}/{feature_set_name}_columns.pkl",
        )

    def build_all_feature_sets(self):

        for feature_set_name in self.feature_sets:

            print(
                f"\nBuilding: {feature_set_name}"
            )

            feature_df = self.build_feature_set(
                feature_set_name
            )

            self.save_feature_set(
                feature_set_name,
                feature_df,
            )

            self.save_feature_columns(
                feature_set_name,
                feature_df,
            )

            print(
                f"Saved: {feature_set_name}.pkl"
            )

            print(
                f"Saved: {feature_set_name}_columns.pkl"
            )