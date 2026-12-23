"""Pembaca NusaX: kalimat yang sama dalam 12 bahasa, berlabel sentimen."""
import pandas as pd

BAHASA = {"indonesian": "Indonesia", "javanese": "Jawa",
          "sundanese": "Sunda", "minangkabau": "Minangkabau",
          "banjarese": "Banjar", "balinese": "Bali", "acehnese": "Aceh",
          "madurese": "Madura", "ngaju": "Ngaju", "buginese": "Bugis",
          "toba_batak": "Batak Toba", "english": "Inggris"}

def baca_nusax(bahasa, bagian):
    return pd.read_csv(f"../data/nusax/{bahasa}_{bagian}.csv")
