import re, pandas as pd
from gensim.models import Word2Vec

latih = pd.read_csv("../data/smsa_train_preprocess.tsv", sep="\t",
                    header=None, names=["teks", "label"])
kalimat = [re.findall(r"[a-z]+", t.lower()) for t in latih.teks]

w2v = Word2Vec(kalimat, vector_size=100, window=5, min_count=5,
               sg=1, epochs=10, seed=42, workers=1)      # sg=1: skip-gram
print("Ukuran kosakata:", len(w2v.wv))
for kata in ["enak", "mahal", "pelayanan"]:
    mirip = w2v.wv.most_similar(kata, topn=5)
    print(f"{kata:<10}:", ", ".join(f"{w} ({s:.2f})" for w, s in mirip))
print("sim(enak, lezat) =", round(float(w2v.wv.similarity("enak", "lezat")), 3))
print("sim(enak, mahal) =", round(float(w2v.wv.similarity("enak", "mahal")), 3))
