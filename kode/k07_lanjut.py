"""Bab 7: jumlah data latih, ketepatan tiap hubungan, kelas kata yang salah, dan jarak dependensi."""
import random, numpy as np
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier
import k07_dependensi as d

def ukur(data=d.uji):
    u = l = n = 0; ada, kena = Counter(), Counter()
    for k in data:
        H, R = d.tebak(k)
        for i, t in enumerate(k, 1):
            if t["pos"] == "PUNCT": continue
            a = H[i] == t.get("asli", t["induk"]); b = a and R[i] == t["rel"]
            n += 1; u += a; l += b; ada[t["rel"]] += 1; kena[t["rel"]] += b
    return u / n, l / n, ada, kena

print("[1] Ketepatan tiap hubungan")
U, L, ada, kena = ukur()
for r, n in ada.most_common(14): print(f"{r:<12} jumlah={n:>5}  LAS={kena[r]/n:.3f}")

print("[2] Kelas kata yang keliru")
semua = sorted({t["pos"] for k in d.uji for t in k} - {"PUNCT"}); r = random.Random(0)
for p in (0, .05, .1, .2):
    data = [[dict(t, pos=r.choice(semua)) if t["pos"] != "PUNCT" and r.random() < p else t for t in k] for k in d.uji]
    a, b, *_ = ukur(data); print(f"keliru {p:.0%}  UAS={a:.3f} LAS={b:.3f}")

print("[3] Panjang kalimat")
for a, b in ((1, 10), (11, 20), (21, 30), (31, 200)):
    k = [k for k in d.uji if a <= len(k) <= b]; x, y, *_ = ukur(k); print(f"{a:>2}-{b:<3} kata  kalimat={len(k):>3}  UAS={x:.3f} LAS={y:.3f}")

print("[4] Jarak dependensi")
def jarak(k, urut): return [abs(urut[i] - urut[t["induk"]]) for i, t in enumerate(k, 1) if t["induk"]]
A, B, kiri = [], [], []
for k in d.latih:
    if len(k) < 2: continue
    A += jarak(k, range(len(k) + 1)); q = list(range(1, len(k) + 1)); r.shuffle(q); B += jarak(k, [0] + q)
    kiri += [t["induk"] < i for i, t in enumerate(k, 1) if t["induk"] and t["pos"] != "PUNCT"]
print(f"sebenarnya={np.mean(A):.2f} kata, diacak={np.mean(B):.2f} kata, bersebelahan={np.mean(np.array(A)==1):.1%}, induk di kiri={np.mean(kiri):.1%}")

print("[5] Jumlah kalimat latih")
for n in (100, 400, 1600):
    F, Y = [], []
    for k in random.Random(0).sample(d.P, n):
        def catat(S, B, anak):
            a = d.oracle(k, S, B, anak); F.append(d.fitur(k, S, B, anak)); Y.append(a); return a
        d.jalan(k, catat)
    v = DictVectorizer(); X = v.fit_transform(F); m = SGDClassifier(loss="log_loss", alpha=3e-6, max_iter=8, tol=None, random_state=0).fit(X, Y)
    d.m, d.W, d.V = m, m.coef_.T.copy(order="C"), v.vocabulary_; a, b, *_ = ukur(); print(f"n={n:<5} UAS={a:.3f} LAS={b:.3f}")
print(f"n={len(d.P):<5} UAS={U:.3f} LAS={L:.3f}")
