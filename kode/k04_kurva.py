import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from data_smsa import latih, uji

def skor(klas, data):
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2),
                      sublinear_tf=True), klas)
    p = m.fit(data.teks, data.label).predict(uji.teks)
    return f1_score(uji.label, p, average="macro")

print("     n   Naive Bayes      SVM linear")
for n in [100, 300, 1000, 3000, 11000]:
    ulang = 1 if n == 11000 else 5
    h = np.array([[skor(MultinomialNB(), d),
                   skor(LinearSVC(class_weight="balanced"), d)]
                  for s in range(ulang)
                  for d in [latih.sample(n, random_state=s)]])
    m, d = h.mean(0), h.std(0)
    print(f"{n:>6}   {m[0]:.3f} ± {d[0]:.3f}   {m[1]:.3f} ± {d[1]:.3f}")

print("\nPengaruh C pada SVM linear")
for C in [0.01, 0.1, 1, 10]:
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                      sublinear_tf=True),
                      LinearSVC(C=C, class_weight="balanced"))
    m.fit(latih.teks, latih.label)
    f = lambda d: f1_score(d.label, m.predict(d.teks), average="macro")
    print(f"C={C:<5} F1 latih={f(latih):.3f}  F1 uji={f(uji):.3f}")
