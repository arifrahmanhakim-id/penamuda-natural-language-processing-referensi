"""Bab 4: kekuatan regularisasi, pemilihan fitur, ambang keputusan, gabungan model, dan ukuran data uji."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score, roc_auc_score
from data_smsa import latih, uji
f1 = lambda p, y=uji.label: f1_score(y, p, average="macro"); Y, U = latih.label.values, uji.label.values
v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); X, Q = v.fit_transform(latih.teks), v.transform(uji.teks)
c = CountVectorizer(min_df=2); H, G = c.fit_transform(latih.teks), c.transform(uji.teks)
print("[1] Kekuatan penghalusan dan regularisasi")
for a in (.01, .1, .5, 1, 5, 20): m = MultinomialNB(alpha=a).fit(H, Y); print(f"NB alpha={a:<5} latih={f1(m.predict(H), Y):.3f} uji={f1(m.predict(G)):.3f}")
for C in (.01, .1, 1, 10, 100): m = LinearSVC(C=C, class_weight="balanced").fit(X, Y); print(f"SVM C={C:<6} latih={f1(m.predict(X), Y):.3f} uji={f1(m.predict(Q)):.3f} |w|={np.linalg.norm(m.coef_):.1f}")
print("[2] Pemilihan fitur khi-kuadrat")
for k in (100, 500, 2000, 10000, X.shape[1]):
    s = SelectKBest(chi2, k=k).fit(X, Y); m = LinearSVC(class_weight="balanced").fit(s.transform(X), Y); print(f"k={k:<6} F1={f1(m.predict(s.transform(Q))):.3f}")
s = chi2(H, Y)[0]; print("teratas:", [c.get_feature_names_out()[i] for i in np.argsort(-s)[:10]])
print("[3] Ambang untuk ulasan negatif")
lr = LogisticRegression(max_iter=2000, C=5).fit(X, Y); p = lr.predict_proba(Q)[:, 0]; y = U == "negative"
print(f"presisi rata-rata={average_precision_score(y, p):.3f} AUC={roc_auc_score(y, p):.3f}")
for t in (.1, .3, .5, .7, .9): z = p >= t; print(f"ambang={t} ditandai={z.sum():>4} presisi={(z&y).sum()/z.sum():.3f} recall={(z&y).sum()/y.sum():.3f}")
print("[4] Menggabungkan model")
nb = MultinomialNB(alpha=.5).fit(H, Y).predict(G); sv = LinearSVC(class_weight="balanced").fit(X, Y).predict(Q); lo = lr.predict(Q)
h = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True); ch = LinearSVC(class_weight="balanced").fit(h.fit_transform(latih.teks), Y).predict(h.transform(uji.teks))
M = {"NB": nb, "Regresi logistik": lo, "SVM kata": sv, "SVM huruf": ch}
for k, z in M.items(): print(f"{k:<18} F1={f1(z):.3f}")
suara = np.array([max(set(b), key=lambda q: (list(b).count(q), q == b[0])) for b in zip(sv, ch, nb)]); print(f"suara terbanyak    F1={f1(suara):.3f}")
print("salah bersama SVM kata & NB:", int(((sv != U) & (nb != U)).sum()), "SVM kata saja:", int(((sv != U) & (nb == U)).sum()), "NB saja:", int(((sv == U) & (nb != U)).sum()))
print("[5] Ukuran data uji"); r = np.random.default_rng(0); b = sv == U
for n in (50, 100, 300, 1000): a = [r.choice(b, n).mean() for _ in range(5000)]; print(f"n={n:<5} rentang 95% akurasi=[{np.quantile(a, .025):.3f}, {np.quantile(a, .975):.3f}]")
