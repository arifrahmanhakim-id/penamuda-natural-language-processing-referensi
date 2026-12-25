import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from data_nusax import BAHASA, baca_nusax

L = {b: baca_nusax(b, "train") for b in BAHASA}
U = {b: baca_nusax(b, "test") for b in BAHASA}
enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
sandi = lambda d: enc.encode(d.text.tolist(), batch_size=64, normalize_embeddings=True)
EL, EU = {b: sandi(d) for b, d in L.items()}, {b: sandi(d) for b, d in U.items()}
LR = lambda C=5: LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
f1 = lambda m, X, d: f1_score(d.label, m.predict(X), average="macro")

id_ = "indonesian"
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
A = LR().fit(v.fit_transform(L[id_].text), L[id_].label)      # huruf, latih Indonesia
B = LR().fit(EL[id_], L[id_].label)                           # embedding, latih Indonesia
semua = np.vstack(list(EL.values())); y = np.concatenate([d.label for d in L.values()])
C = LR().fit(semua, y)                                        # embedding, 12 bahasa
print(f"{'Uji':<12} huruf(id) emb(id)  emb(bahasa sendiri)  "
      "emb(12)  huruf(sendiri)")
R = []
for b, nama in BAHASA.items():
    s = LR().fit(EL[b], L[b].label)
    w = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    h = LR().fit(w.fit_transform(L[b].text), L[b].label)
    r = [f1(A, v.transform(U[b].text), U[b]), f1(B, EU[b], U[b]),
         f1(s, EU[b], U[b]), f1(C, EU[b], U[b]),
         f1(h, w.transform(U[b].text), U[b])]
    if b != "english": R.append(r)
    print(f"{nama:<12}", "  ".join(f"{x:.3f}" for x in r))
print("rata-rata tanpa Inggris:", np.mean(R, 0).round(3))
i = U[id_].set_index("id").index
for b in ("javanese", "banjarese", "buginese", "english"):
    d = U[b].set_index("id"); k = [x for x in i if x in d.index]
    a = EU[id_][[list(i).index(x) for x in k]]; c = EU[b][[list(d.index).index(x) for x in k]]
    print(f"kosinus kalimat sejajar Indonesia-{BAHASA[b]}: {np.sum(a*c, 1).mean():.3f}")
