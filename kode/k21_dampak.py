"""Bab 21: simulasi manfaat antrean prioritas pada ulasan uji SmSA dan rancangan uji cobanya."""
import joblib, numpy as np
from scipy.stats import ttest_ind
from data_smsa import uji
m = joblib.load("model_sentimen.joblib"); neg = list(m.classes_).index("negative")
skor, y = m.predict_proba(uji.teks)[:, neg], (uji.label == "negative").values
BURUK = set("tidak buruk kecewa mahal jelek lama kotor rusak kurang lambat parah gagal".split())
kata = np.array([sum(w in BURUK for w in t.lower().split()) for t in uji.teks])

print("[1] Simulasi 2000 hari: 100 ulasan datang, petugas sempat membalas 20")
r = np.random.default_rng(0); n_neg = []
H, U = ({k: [] for k in ("urut datang", "hitung kata", "model")} for _ in range(2))
for _ in range(2000):
    i = r.choice(len(y), 100, replace=False); n_neg.append(y[i].sum()); acak = r.random(100)
    for k, s in (("urut datang", acak), ("hitung kata", kata[i] + .5 * acak), ("model", skor[i])):
        u = y[i][np.argsort(-s)]; H[k].append(u[:20].sum()); U[k].append(np.flatnonzero(u).mean() + 1)
print(f"rata-rata ulasan negatif per hari={np.mean(n_neg):.1f}")
for k in H:
    print(f"{k:<12} negatif terbalas={np.mean(H[k]):4.1f} dari 20 (P5={np.percentile(H[k], 5):.0f}), urutan rata-rata={np.mean(U[k]):4.1f}")

print("[2] Bila aplikasi hanya dipakai pada sebagian hari")
a, b = np.mean(H["urut datang"]), np.mean(H["model"])
for g in (1, .7, .4, .1): print(f"dipakai {g:.0%} hari: negatif terbalas={g*b + (1-g)*a:.1f}")

print("[3] Peluang uji coba berselang hari menemukan perbedaan (uji t dua sisi, taraf 5%)")
for nama, hari in (("model", 5), ("hitung kata", 5), ("hitung kata", 10), ("hitung kata", 20)):
    X, Y = r.choice(H["urut datang"], (1000, hari)), r.choice(H[nama], (1000, hari))
    print(f"{nama:<12} {hari:>2} hari per kelompok: {np.mean(ttest_ind(Y, X, axis=1).pvalue < .05):.0%}")
