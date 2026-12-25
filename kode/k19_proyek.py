"""Bab 19: garis dasar, ramalan kebutuhan label, label keliru, kebocoran, otomatisasi sebagian, dan jadwal."""
import time, pickle, re, numpy as np
from scipy.optimize import curve_fit
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from data_smsa import latih, uji
Xl, yl, Xu, yu = latih.teks.values, latih.label.values, uji.teks.values, uji.label.values
F = lambda a, b: f1_score(a, b, average="macro")
model = lambda: make_pipeline(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2), LogisticRegression(C=10, max_iter=300, class_weight="balanced"))

print("[1] Garis dasar")
POS = set("enak bagus nyaman murah suka mantap puas ramah lezat indah senang cocok".split())
NEG = set("tidak buruk kecewa mahal jelek lama kotor rusak kurang lambat parah gagal".split())
def aturan(t):
    w = re.findall(r"\w+", t.lower()); s = sum(x in POS for x in w) - sum(x in NEG for x in w)
    return "positive" if s > 0 else "negative" if s < 0 else "neutral"
print(f"{'aturan 24 kata':<22} F1={F(yu, [aturan(t) for t in Xu]):.3f}")
for nm, m in (("kelas terbanyak", make_pipeline(TfidfVectorizer(max_features=10), DummyClassifier())), ("naive Bayes", make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=.1))), ("regresi logistik", model())):
    t0 = time.time(); m.fit(Xl, yl); t1 = time.time(); p = m.predict(Xu); t2 = time.time()
    print(f"{nm:<22} F1={F(yu, p):.3f} latih={t1-t0:5.1f} dtk, {len(Xu)/(t2-t1):7.0f} teks/dtk, {len(pickle.dumps(m))/1e6:5.1f} MB")
penuh = m

print("[2] Ramalan kurva belajar dari label yang sedikit")
def rata(n, k=5, salah=0.):
    h = []
    for b in range(k):
        r = np.random.default_rng(b); i = r.choice(len(Xl), n, replace=False); y = yl[i].copy(); j = r.random(n) < salah
        y[j] = [r.choice([c for c in ("negative", "neutral", "positive") if c != a]) for a in y[j]]
        h.append(F(yu, model().fit(Xl[i], y).predict(Xu)))
    return np.mean(h), np.std(h)
N = [125, 250, 500, 1000, 2000]; H = [rata(n) for n in N]
for n, (a, s) in zip(N, H): print(f"n={n:<6} F1={a:.3f} +- {s:.3f}")
f = lambda n, a, b, c: c - a * n ** (-b)
for batas in (4, 5):
    P, _ = curve_fit(f, N[:batas], [a for a, _ in H[:batas]], p0=(3, .5, .9), bounds=((0, .05, .5), (50, 2, 1)), maxfev=20000)
    print(f"dari {N[batas-1]} label: a={P[0]:.2f} b={P[1]:.2f} c={P[2]:.3f} -> ramalan 4000: {f(4000, *P):.3f}, 11000: {f(11000, *P):.3f}")
print(f"kenyataan 4000: {rata(4000, 3)[0]:.3f}, 11000: {F(yu, penuh.predict(Xu)):.3f}")

print("[3] Label latih yang keliru, 2000 ulasan")
for s in (0, .05, .1, .2, .3): print(f"keliru={s:.0%} F1={rata(2000, 4, s)[0]:.3f}")

print("[4] Kebocoran: ciri dipilih sebelum data dibagi, label acak")
r = np.random.default_rng(0); A, B = [], []
for _ in range(10):
    X, y = r.normal(size=(100, 5000)), r.integers(0, 2, 100)
    Xp = SelectKBest(f_classif, k=20).fit_transform(X, y)    # melihat semua label
    A.append(cross_val_score(LogisticRegression(max_iter=300), Xp, y, cv=5).mean())
    m = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=300))
    B.append(cross_val_score(m, X, y, cv=5).mean())
print(f"pilih ciri di luar validasi silang: akurasi={np.mean(A):.3f} | di dalam: akurasi={np.mean(B):.3f}")

print("[5] Otomatisasi sebagian")
P = penuh.predict_proba(Xu); y = P.max(1); g = penuh.classes_[P.argmax(1)] == yu; u = np.argsort(-y)
for c in (1, .9, .8, .7, .6, .5):
    k = int(c * len(u)); print(f"otomatis={c:.0%} ambang={y[u[k-1]]:.2f} akurasi={g[u[:k]].mean():.3f} salah lolos={int((~g[u[:k]]).sum())} ditinjau={len(u)-k}")

print("[6] Simulasi jadwal, 100000 kali (hari kerja)")
T = dict(rumusan=(3, 5, 10), data=(8, 12, 30), label=(10, 15, 35), model=(5, 10, 20), uji=(4, 6, 12), layanan=(8, 12, 25), percontohan=(10, 15, 25))
r = np.random.default_rng(1); J = sum(r.triangular(*v, 100000) for v in T.values())
print(f"jumlah perkiraan terlazim={sum(v[1] for v in T.values())} rata-rata={J.mean():.1f} simpangan={J.std():.1f} P50={np.percentile(J,50):.0f} P80={np.percentile(J,80):.0f} P95={np.percentile(J,95):.0f} peluang selesai dalam 75 hari={np.mean(J<=75):.3f}")
