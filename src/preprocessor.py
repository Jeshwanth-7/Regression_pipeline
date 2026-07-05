import pandas as pd
from rdkit import Chem


class Preprocessor:

    def __init__(self, df, smiles_column, target_column):

        self.df = df.copy()

        self.smiles_column = smiles_column

        self.target_column = target_column

        self.report = {}

    def remove_missing_smiles(self):

        before = len(self.df)

        self.df = self.df.dropna(subset=[self.smiles_column])

        self.df = self.df[self.df[self.smiles_column].astype(str).str.strip() != ""]

        self.report["Missing_SMILES_Removed"] = before - len(self.df)

    def remove_missing_target(self):

        before = len(self.df)

        self.df = self.df.dropna(subset=[self.target_column])

        self.report["Missing_Target_Removed"] = before - len(self.df)

    def remove_duplicate_smiles(self):

        before = len(self.df)

        self.df = self.df.drop_duplicates(subset=[self.smiles_column])

        self.report["Duplicate_SMILES_Removed"] = before - len(self.df)

    def canonicalize_smiles(self):

        canonical_smiles = []

        valid_indices = []

        invalid_count = 0

        for idx, smiles in enumerate(self.df[self.smiles_column]):

            mol = Chem.MolFromSmiles(str(smiles))

            if mol is not None:

                canonical_smiles.append(
                    Chem.MolToSmiles(
                        mol,
                        canonical=True,
                    )
                )

                valid_indices.append(idx)

            else:

                invalid_count += 1

        self.df = self.df.iloc[valid_indices].reset_index(drop=True)

        self.df[self.smiles_column] = canonical_smiles

        self.report["Invalid_SMILES_Removed"] = invalid_count

    def remove_duplicate_canonical_smiles(self):

        before = len(self.df)

        self.df = self.df.drop_duplicates(subset=[self.smiles_column])

        self.report["Duplicate_Canonical_SMILES_Removed"] = before - len(self.df)

    def remove_salts(self):

        print("Salt removal currently disabled.")

    def generate_report(self):

        self.report["Final_Rows"] = len(self.df)

        report_df = pd.DataFrame([self.report])

        report_df.to_csv(
            "results/preprocessing_report.csv",
            index=False,
        )

        print("\n===== PREPROCESSING REPORT =====")

        for key, value in self.report.items():

            print(f"{key}: {value}")

    def preprocess(self, remove_salts=False):

        self.report["Original_Rows"] = len(self.df)

        self.remove_missing_smiles()

        self.remove_missing_target()

        self.remove_duplicate_smiles()

        self.canonicalize_smiles()

        self.remove_duplicate_canonical_smiles()

        if remove_salts:

            self.remove_salts()

        self.generate_report()

        self.df.to_csv(
            "data/processed/clean_dataset.csv",
            index=False,
        )

        return self.df
