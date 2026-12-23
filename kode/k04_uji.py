import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from data_smsa import latih, uji

v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X, Z = v.fit_transform(latih.teks), v.transform(uji.teks)
y = uji.label.to_numpy()
model = {"NB": MultinomialNB(),
         "RL": LogisticRegression(max_iter=2000,
                                  class_weight="balanced"),
         "SVM": LinearSVC(class_weight="balanced")}
P = {n: m.fit(X, latih.label).predict(Z) for n, m in model.items()}

# 1. Uji McNemar (eksak)
for a, b in [("SVM", "RL"), ("SVM", "NB")]:
    n10 = int(((P[a] == y) & (P[b] != y)).sum())
    n01 = int(((P[a] != y) & (P[b] == y)).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue
    print(f"{a} vs {b}: hanya {a} benar={n10}, "
          f"hanya {b} benar={n01}, p={p:.4f}")

# 2. Selang kepercayaan bootstrap untuk F1-makro
rng = np.random.default_rng(42)
f1 = lambda p, i: f1_score(y[i], p[i], average="macro")
idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
for n in P:
    lo, hi = np.percentile([f1(P[n], i) for i in idx], [2.5, 97.5])
    print(f"{n:<3} F1={f1(P[n], slice(None)):.3f}  "
          f"selang 95% = [{lo:.3f}; {hi:.3f}]")
d = [f1(P["SVM"], i) - f1(P["RL"], i) for i in idx]
print("Selisih SVM-RL: selang 95% =",
      np.percentile(d, [2.5, 97.5]).round(3))

# 3. Kalibrasi regresi logistik dan Naive Bayes
for n in ("RL", "NB"):
    q = model[n].predict_proba(Z); yakin = q.max(1)
    benar = P[n] == y; ece = 0
    print(f"\n{n}: keyakinan -> akurasi (jumlah)")
    for lo in np.arange(0.3, 1.0, 0.1):
        m = (yakin > lo) & (yakin <= lo + 0.1)
        if m.sum():
            ece += m.mean() * abs(benar[m].mean() - yakin[m].mean())
            print(f"  {yakin[m].mean():.2f} -> {benar[m].mean():.2f}"
                  f" ({m.sum()})")
    print(f"  ECE = {ece:.3f}")
