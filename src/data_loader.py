import pandas as pd


class DataLoader:

    def __init__(
        self,
        dataset_path,
        smiles_column,
        target_column
    ):
        self.dataset_path = dataset_path
        self.smiles_column = smiles_column
        self.target_column = target_column

    def load_data(self):

        df = pd.read_csv(self.dataset_path)

        smiles = df[self.smiles_column]

        y = df[self.target_column]

        return df, smiles, y