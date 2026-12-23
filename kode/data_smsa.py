"""Pembaca data SmSA yang dipakai berulang di banyak bab."""
import pandas as pd

def baca_smsa(bagian):
    return pd.read_csv(f"../data/smsa_{bagian}_preprocess.tsv", sep="\t",
                       header=None, names=["teks", "label"])

latih, uji = baca_smsa("train"), baca_smsa("valid")
