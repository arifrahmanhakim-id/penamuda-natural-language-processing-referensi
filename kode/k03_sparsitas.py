import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
latih = pd.read_csv("../data/smsa_train_preprocess.tsv", sep="\t",
                    header=None, names=["teks", "label"])
for ng in [(1, 1), (1, 2)]:
    X = TfidfVectorizer(ngram_range=ng).fit_transform(latih.teks)
    n_dok, n_fitur = X.shape
    kepadatan = X.nnz / (n_dok * n_fitur)
    print(f"n-gram {ng}: {n_dok} dokumen x {n_fitur} fitur, "
          f"nilai tak-nol {X.nnz}, kepadatan {kepadatan:.4%}")
