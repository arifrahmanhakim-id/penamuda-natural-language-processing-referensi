import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from data_nusax import BAHASA, baca_nusax

def data(bagian):
    T, y = [], []
    for b, nama in BAHASA.items():
        d = baca_nusax(b, bagian); T += d.text.tolist(); y += [nama] * len(d)
    return T, np.array(y)

(T, y), (U, z) = data("train"), data("test")
print(len(T), "kalimat latih,", len(U), "kalimat uji,", len(BAHASA), "bahasa")
model = {}
for nama, a, r in [("Kata", "word", (1, 1)), ("Huruf 1-3", "char_wb", (1, 3)),
                   ("Huruf 1-5", "char_wb", (1, 5))]:
    m = make_pipeline(TfidfVectorizer(analyzer=a, ngram_range=r,
                      sublinear_tf=True), MultinomialNB(alpha=0.1))
    model[nama] = m.fit(T, y); print(f"{nama:<10} akurasi={m.score(U, z):.3f}")
m = model["Huruf 1-5"]
for n in (1, 2, 3, 5, 10):
    pendek = [" ".join(t.split()[:n]) for t in U]
    print(f"{n:>2} kata pertama: akurasi={m.score(pendek, z):.3f}")
L = list(BAHASA.values()); C = confusion_matrix(z, m.predict(U), labels=L)
C0 = C.copy(); np.fill_diagonal(C0, 0)
for i in np.argsort(-C0.ravel())[:6]:
    a, b = divmod(i, len(L)); print(f"{L[a]} dikira {L[b]}: {C[a, b]}")
print({l: round(C[i, i] / C[i].sum(), 3) for i, l in enumerate(L)})
campur = ["Filmnya bagus banget, recommended pokoknya",
          "Aku wis mangan nang omah", "Abdi bade ka pasar",
          "Meeting besok di-reschedule ya, please confirm"]
for t in campur:
    p = m.predict_proba([t])[0]; i = np.argsort(-p)[:2]
    print(t, "->", [(str(m.classes_[j]), round(float(p[j]), 2)) for j in i])
