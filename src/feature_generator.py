from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import MACCSkeys
from rdkit.Chem import rdMolDescriptors
from rdkit import DataStructs
from rdkit.Avalon.pyAvalonTools import GetAvalonFP
from mordred import Calculator
from mordred import descriptors
from padelpy import from_smiles


import pandas as pd
import numpy as np
import joblib


class FeatureGenerator:

    def __init__(self, df, smiles_column):

        self.df = df
        self.smiles_column = smiles_column

    def generate_molecules(self):

        mols = []
        valid_indices = []

        for idx, smiles in enumerate(self.df[self.smiles_column]):

            mol = Chem.MolFromSmiles(str(smiles))

            if mol is not None:

                mols.append(mol)
                valid_indices.append(idx)

        clean_df = self.df.iloc[valid_indices].reset_index(drop=True)

        clean_df.to_csv(
            "data/processed/clean_dataset.csv",
            index=False,
        )

        joblib.dump(
            mols,
            "artifacts/features/molecules.pkl",
        )

        return mols, clean_df

    def generate_morgan_1024(self, mols):

        fingerprints = []

        for mol in mols:

            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                radius=2,
                nBits=1024,
            )

            arr = np.zeros((1024,), dtype=int)

            DataStructs.ConvertToNumpyArray(fp, arr)

            fingerprints.append(arr)

        morgan_df = pd.DataFrame(
            fingerprints,
            columns=[f"morgan1024_{i}" for i in range(1024)],
        )

        joblib.dump(
            morgan_df,
            "artifacts/features/morgan1024.pkl",
        )

        return morgan_df

    def generate_morgan_2048(self, mols):

        fingerprints = []

        for mol in mols:

            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                radius=2,
                nBits=2048,
            )

            arr = np.zeros((2048,), dtype=int)

            DataStructs.ConvertToNumpyArray(fp, arr)

            fingerprints.append(arr)

        morgan_df = pd.DataFrame(
            fingerprints,
            columns=[f"morgan2048_{i}" for i in range(2048)],
        )

        joblib.dump(
            morgan_df,
            "artifacts/features/morgan2048.pkl",
        )

        return morgan_df

    def generate_maccs(self, mols):

        fingerprints = []

        for mol in mols:

            fp = MACCSkeys.GenMACCSKeys(mol)

            arr = np.zeros((167,), dtype=int)

            DataStructs.ConvertToNumpyArray(fp, arr)

            fingerprints.append(arr)

        maccs_df = pd.DataFrame(
            fingerprints,
            columns=[f"maccs_{i}" for i in range(167)],
        )

        joblib.dump(
            maccs_df,
            "artifacts/features/maccs.pkl",
        )

        return maccs_df

    def generate_avalon(self, mols):

        fingerprints = []

        for mol in mols:

            fp = GetAvalonFP(
                mol,
                nBits=1024,
            )

            arr = np.zeros((1024,), dtype=int)

            DataStructs.ConvertToNumpyArray(
                fp,
                arr,
            )

            fingerprints.append(arr)

        avalon_df = pd.DataFrame(
            fingerprints,
            columns=[f"avalon_{i}" for i in range(1024)],
        )

        joblib.dump(
            avalon_df,
            "artifacts/features/avalon.pkl",
        )

        return avalon_df

    def generate_atom_pair(self, mols):

        fingerprints = []

        for mol in mols:

            fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol,
                nBits=2048,
            )

            arr = np.zeros((2048,), dtype=int)

            DataStructs.ConvertToNumpyArray(fp, arr)

            fingerprints.append(arr)

        atompair_df = pd.DataFrame(
            fingerprints,
            columns=[f"atompair_{i}" for i in range(2048)],
        )

        joblib.dump(
            atompair_df,
            "artifacts/features/atompair.pkl",
        )

        return atompair_df

    def generate_torsion(self, mols):

        fingerprints = []

        for mol in mols:

            fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(
                mol,
                nBits=2048,
            )

            arr = np.zeros((2048,), dtype=int)

            DataStructs.ConvertToNumpyArray(fp, arr)

            fingerprints.append(arr)

        torsion_df = pd.DataFrame(
            fingerprints,
            columns=[f"torsion_{i}" for i in range(2048)],
        )

        joblib.dump(
            torsion_df,
            "artifacts/features/torsion.pkl",
        )

        return torsion_df

    def generate_mordred(self, mols):

        calc = Calculator(
            descriptors,
            ignore_3D=True,
        )

        mordred_df = calc.pandas(mols)

        mordred_df = mordred_df.apply(
            pd.to_numeric,
            errors="coerce",
        )
        mordred_df = mordred_df.dropna(
            axis=1, how="all"
        )  # Drop columns with all NaN values
        mordred_df = mordred_df.fillna(mordred_df.median())

        mordred_df.columns = [f"mordred_{col}" for col in mordred_df.columns]

        joblib.dump(
            mordred_df,
            "artifacts/features/mordred.pkl",
        )

        return mordred_df

    def generate_padel(self, smiles_list):

        rows = []

        for smiles in smiles_list:

            try:

                desc = from_smiles(smiles)

                rows.append(desc)

            except Exception:

                rows.append(None)

        padel_df = pd.DataFrame(rows)

        padel_df = padel_df.apply(
            pd.to_numeric,
            errors="coerce",
        )
        padel_df = padel_df.dropna(
            axis=1, how="all"
        )  # Drop columns with all NaN values
        padel_df = padel_df.fillna(padel_df.median())

        padel_df.columns = [f"padel_{col}" for col in padel_df.columns]

        joblib.dump(
            padel_df,
            "artifacts/features/padel.pkl",
        )

        return padel_df

    def generate_all(self):

        mols, clean_df = self.generate_molecules()

        self.generate_morgan_1024(mols)

        self.generate_morgan_2048(mols)

        self.generate_maccs(mols)

        self.generate_avalon(mols)

        self.generate_atom_pair(mols)

        self.generate_torsion(mols)

        self.generate_mordred(mols)

        self.generate_padel(clean_df[self.smiles_column].tolist())
        return mols, clean_df
        import glob
        import os

        for file in glob.glob("*.smi"):
            os.remove(file)
        for file in glob.glob("*.mol"):
            os.remove(file)
