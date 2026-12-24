"""Bab 21: antrean, percobaan ulang, tembolok, ukuran rilis kenari, dan ketersediaan rangkaian."""
import numpy as np, math
from collections import OrderedDict
r = np.random.default_rng(0)
print("[1] Antrean satu dan dua pelayan, layanan rata-rata 100 ms")
def antre(rho, c, n=200000):
    d = np.cumsum(r.exponential(100 / (rho * c), n)); L = r.exponential(100, n); bebas = [0.] * c; w = np.empty(n)
    for i in range(n): j = min(range(c), key=bebas.__getitem__); a = max(d[i], bebas[j]); bebas[j] = a + L[i]; w[i] = bebas[j] - d[i]
    return w[n//10:]
for rho in (.5, .7, .8, .9, .95):
    a, b = antre(rho, 1), antre(rho, 2); print(f"beban={rho:.2f} satu pelayan: rata-rata={a.mean():6.0f} p95={np.quantile(a,.95):6.0f} | dua pelayan: rata-rata={b.mean():6.0f} p95={np.quantile(b,.95):6.0f} ms")
print("[2] Percobaan ulang")
for p in (.01, .1, .3, .5): print(f"gagal={p:.0%} tanpa ulang berhasil={1-p:.1%} tiga kali coba berhasil={1-p**3:.2%} beban menjadi={1+p+p*p:.2f} kali")
print("[3] Tembolok LRU, 10.000 pertanyaan berbeda dengan sebaran Zipf")
P = 1 / np.arange(1, 10001); P /= P.sum(); q = r.choice(10000, 100000, p=P)
for k in (100, 500, 1000, 5000):
    c, kena = OrderedDict(), 0
    for x in q:
        if x in c: kena += 1; c.move_to_end(x)
        else:
            c[x] = 1
            if len(c) > k: c.popitem(last=False)
    h = kena / len(q); print(f"isi={k:<5} terjawab dari tembolok={h:.1%} latensi rata-rata={h*5+(1-h)*2000:.0f} ms")
print("[4] Kenari: galat naik dari 1% menjadi 2%")
for n in (200, 500, 1000, 2500, 5000):
    a, b = r.binomial(n, .01, 20000) / n, r.binomial(n, .02, 20000) / n; pp = (a + b) / 2; z = (b - a) / np.sqrt(np.maximum(2 * pp * (1 - pp) / n, 1e-12)); print(f"n={n:<5} per versi, kemunduran terdeteksi={np.mean(z > 1.645):.1%}")
print("[5] Ketersediaan"); 
for k in (1, 3, 5): print(f"{k} layanan berurutan 99,9%: {.999**k:.4%}, henti per bulan={(1-.999**k)*30*24*60:.0f} menit")
