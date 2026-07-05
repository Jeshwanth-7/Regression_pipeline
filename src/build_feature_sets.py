import os
import joblib
import pandas as pd


class FeatureSetBuilder:

    def __init__(self):

        self.feature_dir = "artifacts/features"
        self.feature_set_dir = "artifacts/feature_sets"

        os.makedirs(
            self.feature_set_dir,
            exist_ok=True,
        )

        self.feature_sets = [
            # Descriptor Sets
            "mordred",
            "padel",
            "mordred+padel",
            # Fingerprint Sets
            "morgan1024",
            "morgan2048",
            "maccs",
            "avalon",
            "atompair",
            "torsion",
            # Hybrid Sets
            "mordred+morgan1024",
            "mordred+morgan2048",
            "mordred+maccs",
            "mordred+avalon",
            "mordred+atompair",
            "mordred+torsion",
            "padel+morgan1024",
            "padel+morgan2048",
            "padel+maccs",
            "padel+avalon",
            "padel+atompair",
            "padel+torsion",
            "mordred+padel+morgan1024",
            "mordred+padel+morgan2048",
            "mordred+padel+maccs",
            "mordred+padel+avalon",
        ]

    def load_feature(self, feature_name):

        return joblib.load(f"{self.feature_dir}/{feature_name}.pkl")

    def build_feature_set(self, feature_set_name):

        feature_names = feature_set_name.split("+")

        dfs = []

        for feature_name in feature_names:

            df = self.load_feature(
                feature_name,
            )

            dfs.append(df)

        final_df = pd.concat(
            dfs,
            axis=1,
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
            f"{self.feature_set_dir}/{feature_set_name}.pkl",
        )

        print(f"Saved: {feature_set_name}.pkl | Shape: {feature_df.shape}")

    def build_all_feature_sets(self):

        for feature_set_name in self.feature_sets:

            print(f"\nBuilding: {feature_set_name}")

            feature_df = self.build_feature_set(
                feature_set_name,
            )

            self.save_feature_set(
                feature_set_name,
                feature_df,
            )

        print("\nAll feature sets created successfully.")


if __name__ == "__main__":

    builder = FeatureSetBuilder()

    builder.build_all_feature_sets()
