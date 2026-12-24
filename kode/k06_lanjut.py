"""Bab 6: algoritma maju, perceptron terstruktur, kesalahan penanda, kurva belajar CRF."""
import itertools, random, numpy as np, sklearn_crfsuite
from collections import Counter, defaultdict
from k06_crf import D, fitur, entitas, nilai
from data_label import baca_kalimat

print("[1] Algoritma maju untuk kalimat dua kata")
tag = ["N", "V"]; awal = np.array([.7, .3]); A = np.array([[.4, .6], [.8, .2]])
E = np.array([[.1, .01], [.001, .05]])
for t in itertools.product(range(2), repeat=2):
    print("-".join(tag[i] for i in t), f"{awal[t[0]]*E[t[0],0]*A[t[0],t[1]]*E[t[1],1]:.8f}")
a = awal * E[:, 0]; print("alfa 1:", a); a = (a @ A) * E[:, 1]
print("alfa 2:", a, " P(kalimat) =", round(a.sum(), 8)); print("P(V | kalimat) =", round(a[1] / a.sum(), 3))

print("\n[2] Penanda perceptron terstruktur rata-rata")
rapi = lambda f: [[(w.lower(), t[2:]) for w, t in k] for k in baca_kalimat(f)]
latih, uji = rapi("../data/posp_train.txt"), rapi("../data/posp_test.txt")
frek = Counter(w for k in latih for w, _ in k)
T = sorted({t for k in latih for _, t in k})

def ciri(K, i, lalu):
    g = lambda j: K[j] if 0 <= j < len(K) else "<batas>"
    w = K[i]
    return ("kata=" + w, "akhir3=" + w[-3:], "akhir2=" + w[-2:], "awal3=" + w[:3],
            "lalu=" + lalu, "sblm=" + g(i-1), "ssdh=" + g(i+1), "lalu+kata=" + lalu + w)

class Perceptron:
    def __init__(s): s.w = defaultdict(lambda: np.zeros(len(T))); s.jml = defaultdict(lambda: np.zeros(len(T))); s.n = 1
    def tebak(s, K):
        h, lalu = [], "<awal>"
        for i in range(len(K)):
            j = int(sum(s.w[c] for c in ciri(K, i, lalu) if c in s.w).argmax()) if i or s.w else 0
            lalu = T[j]; h.append(lalu)
        return h
    def latih(s, data, putaran):
        acak = random.Random(0); ke = {t: i for i, t in enumerate(T)}
        for p in range(putaran):
            acak.shuffle(data)
            for k in data:
                K = [w for w, _ in k]; lalu = "<awal>"
                for i, (_, t) in enumerate(k):
                    c = ciri(K, i, lalu); j = int(np.sum([s.w[x] for x in c], 0).argmax())
                    if T[j] != t:
                        for x in c:
                            s.w[x][ke[t]] += 1; s.jml[x][ke[t]] += s.n
                            s.w[x][j] -= 1; s.jml[x][j] -= s.n
                    lalu = T[j]; s.n += 1
        for x in s.w: s.w[x] = s.w[x] - s.jml[x] / s.n
        return s

def ukur(f):
    b = n = bb = nb = 0; salah = Counter(); per = defaultdict(Counter)
    for k in uji:
        for (w, t), p in zip(k, f([w for w, _ in k])):
            n += 1; b += p == t; per[t]["n"] += 1; per[t]["b"] += p == t; per[p]["t"] += 1
            if p != t: salah[t, p] += 1
            if w not in frek: nb += 1; bb += p == t
    return b / n, bb / nb, salah, per
m = Perceptron().latih(list(latih), 5); ak, br, salah, per = ukur(m.tebak)
print(f"akurasi={ak:.3f}  kata baru={br:.3f}  ciri={len(m.w)}")
print("salah terbanyak:", [(a, p, n) for (a, p), n in salah.most_common(6)], "dari", sum(salah.values()))
for t in ("NNO", "NNP", "VBT", "VBI", "ADJ", "NUM", "PPO"):
    c = per[t]; P, R = c["b"] / c["t"], c["b"] / c["n"]; print(f"  {t}  n={c['n']:>4}  P={P:.3f} R={R:.3f} F1={2*P*R/(P+R):.3f}")

print("\n[3] CRF pada NERGrit")
y = lambda K: [[t for _, t in k] for k in K]; X = lambda K: [[fitur(k, i) for i in range(len(k))] for k in K]
XL, YL, XU, YU = X(D["train"]), y(D["train"]), X(D["test"]), y(D["test"])
def crf(n=None, c1=.1, c2=.1): return sklearn_crfsuite.CRF(c1=c1, c2=c2, max_iterations=100).fit(XL[:n], YL[:n])
for n in (100, 200, 400, 800, 1672):
    p, r, f = nilai(YU, crf(n).predict(XU))["MIKRO"]; print(f"latih={n:>4}  P={p:.3f} R={r:.3f} F1={f:.3f}")
for c1 in (0, .1, 1, 3):
    q = crf(c1=c1); f = nilai(YU, q.predict(XU))["MIKRO"][2]; print(f"c1={c1:<3}  ciri aktif={len(q.state_features_):>6}  F1={f:.3f}")
P = crf().predict(XU); L = defaultdict(lambda: [0, 0])
for a, t in zip(YU, P):
    A_, T_ = entitas(a), entitas(t)
    for e in A_: k = min(e[2]-e[1], 4); L[k][0] += 1; L[k][1] += e in T_
print("recall menurut panjang:", {k: (n, round(b/n, 3)) for k, (n, b) in sorted(L.items())})

print("\n[4] Garis dasar kamus nama")
kamus = defaultdict(Counter)
for k in D["train"]:
    for j, a, z in entitas([t for _, t in k]): kamus[tuple(w.lower() for w, _ in k[a:z])][j] += 1
def cari(k):
    w = [x[0].lower() for x in k]; h = ["O"] * len(w); i = 0
    while i < len(w):
        for z in range(min(len(w), i + 8), i, -1):
            if tuple(w[i:z]) in kamus:
                j = kamus[tuple(w[i:z])].most_common(1)[0][0]; h[i:z] = ["B-" + j] + ["I-" + j] * (z-i-1); i = z - 1; break
        i += 1
    return h
p, r, f = nilai(YU, [cari(k) for k in D["test"]])["MIKRO"]; print(f"{len(kamus)} nama  P={p:.3f} R={r:.3f} F1={f:.3f}")
