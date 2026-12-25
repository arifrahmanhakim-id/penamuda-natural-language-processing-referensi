"""Bab 20: gangguan ejaan, keanggotaan data latih, derau Laplace, menahan jawaban, dan mutu penyamaran."""
import re, random, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from data_smsa import latih, uji
from k20_pii import samarkan
f1 = lambda a, b: f1_score(a, b, average="macro")
buat = lambda C=1., **v: make_pipeline(TfidfVectorizer(sublinear_tf=True, **v), LogisticRegression(max_iter=3000, C=C, class_weight="balanced"))

print("\n[1] Gangguan ejaan")
def ganggu(t, bagian, acak):
    K = t.split()
    for i in acak.sample(range(len(K)), round(bagian * len(K))):
        w = K[i]
        if len(w) > 3:
            j = acak.randrange(len(w) - 1)
            K[i] = w[:j] + w[j+1] + w[j] + w[j+2:]
    return " ".join(K)
kata = buat(ngram_range=(1, 2), min_df=2).fit(latih.teks, latih.label)
huruf = buat(analyzer="char_wb", ngram_range=(2, 4), min_df=3).fit(latih.teks, latih.label)
r = random.Random(0); tambah = [ganggu(t, .3, r) for t in latih.teks]
import pandas as pd
kebal = buat(ngram_range=(1, 2), min_df=2).fit(pd.concat([latih.teks, pd.Series(tambah)]), pd.concat([latih.label, latih.label]))
for b in (0, .1, .2, .3, .5):
    r = random.Random(1); T = [ganggu(t, b, r) for t in uji.teks]
    print(f"kata terganggu {b:.0%}  kata={f1(uji.label, kata.predict(T)):.3f} huruf={f1(uji.label, huruf.predict(T)):.3f} dilatih dengan gangguan={f1(uji.label, kebal.predict(T)):.3f}")

print("\n[2] Menebak keanggotaan data latih")
a = latih.sample(4000, random_state=0); masuk, luar = a[:2000], a[2000:]
for C in (.1, 1, 10, 100):
    m = buat(C, ngram_range=(1, 2)).fit(masuk.teks, masuk.label); k = list(m.classes_)
    p = lambda d: m.predict_proba(d.teks)[np.arange(len(d)), [k.index(y) for y in d.label]]
    P, L = p(masuk), p(luar)
    print(f"C={C:<5} akurasi latih={m.score(masuk.teks, masuk.label):.3f} luar={m.score(luar.teks, luar.label):.3f} AUC={roc_auc_score([1]*2000+[0]*2000, np.r_[P, L]):.3f}")

print("\n[3] Derau Laplace pada hitungan")
acak = np.random.default_rng(0); n = int((uji.label == "negative").sum()); print("hitungan sebenarnya", n)
for e in (.01, .1, 1, 5):
    d = acak.laplace(0, 1 / e, 10000); print(f"epsilon={e:<5} contoh={n + d[0]:.1f} galat mutlak rata-rata={abs(d).mean():.2f} 95% di bawah {np.quantile(abs(d), .95):.1f}")

print("\n[4] Menahan jawaban ketika ragu")
p = kata.predict_proba(uji.teks); y = kata.predict(uji.teks) == uji.label
for t in (0, .5, .6, .7, .8, .9):
    j = p.max(1) >= t; print(f"ambang={t:<3}  dijawab={j.mean():.1%}  akurasi={y[j].mean():.3f}  salah lolos={(~y[j]).sum()}")

print("\n[5] Mutu penyamaran pada 400 kalimat rekaan")
r = random.Random(3); g = lambda n: "".join(r.choice("0123456789") for _ in range(n))
nomor = [lambda: "08" + r.choice("123578") + g(8), lambda: f"08{r.choice('12')}{g(1)}-{g(4)}-{g(4)}", lambda: f"+62 8{g(2)} {g(4)} {g(3)}", lambda: f"0 8 1 2 {' '.join(g(7))}"]
polos = [lambda: "pesanan " + g(6), lambda: "resi " + g(12), lambda: "harga Rp" + g(2) + ".000", lambda: "tahun 20" + g(2)]
D = [(f"tolong hubungi {r.choice(nomor)()} segera", 1) for _ in range(200)] + [(f"saya punya {r.choice(polos)()} di aplikasi", 0) for _ in range(200)]
T = [int("TELEPON" in samarkan(t)[1]) for t, _ in D]; Y = [y for _, y in D]
tp = sum(a & b for a, b in zip(T, Y))
print(f"presisi={tp/sum(T):.3f} recall={tp/200:.3f}"); print("lolos:", [t for (t, y), h in zip(D, T) if y and not h][:3])
