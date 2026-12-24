"""Bab 17: daya uji, pengambilan ulang berpasangan, banyak perbandingan, dan kebocoran pertanyaan."""
import numpy as np
r = np.random.default_rng(0)
print("[1] Peluang menemukan perbedaan nyata (uji McNemar tepat hampiran)")
from scipy.stats import binom
def daya(n, a, b, sama, M=4000):
    # sama = bagian pertanyaan yang dijawab identik oleh kedua sistem
    b10, b01 = (1 - sama - (b - a)) / 2, (1 - sama + (b - a)) / 2; k = r.multinomial(n, [b10, b01, sama], M); m = k[:, 0] + k[:, 1]; p = 2 * binom.cdf(np.minimum(k[:, 0], k[:, 1]), m, .5); return np.mean((np.minimum(p, 1) < .05) & (k[:, 1] > k[:, 0]))
for n in (20, 50, 100, 200, 400, 800): print(f"n={n:<4}", " ".join(f"selisih {d:.0%}={daya(n, .7, .7+d, .75):.2f}" for d in (.05, .10, .20)))
print("[2] Selang selisih: berpasangan dan tidak")
n = 100; s = r.random(n); A = (s + r.normal(0, .15, n) < .70).astype(int); B = (s + r.normal(0, .15, n) < .78).astype(int); print(f"A={A.mean():.2f} B={B.mean():.2f} sama={np.mean(A==B):.2f}")
i = r.integers(0, n, (10000, n)); j = r.integers(0, n, (10000, n)); p = B[i].mean(1) - A[i].mean(1); t = B[i].mean(1) - A[j].mean(1)
for nm, x in (("berpasangan", p), ("tidak berpasangan", t)): print(f"{nm:<18} selang 95%=[{np.quantile(x,.025):+.3f}, {np.quantile(x,.975):+.3f}] lebar={np.quantile(x,.975)-np.quantile(x,.025):.3f}")
print("[3] Memilih yang terbaik dari banyak pengaturan yang sebenarnya sama (ketepatan 0,70)")
for m in (1, 5, 20, 100): print(f"pengaturan={m:<4}", " ".join(f"n={n}: skor pemenang={(r.binomial(n, .7, (20000, m))/n).max(1).mean():.3f}" for n in (20, 100, 1000)))
print("[4] Penilai otomatis: koreksi Rogan-Gladen dan ketidakpastiannya")
for q in (.95, .85, .75):
    n = 200; a = r.binomial(n, .7*q + .3*(1-q), 20000) / n; k = (a + q - 1) / (2*q - 1); print(f"kepekaan=kekhususan={q}: mentah={a.mean():.3f} terkoreksi={k.mean():.3f} simpangan {a.std():.3f} menjadi {k.std():.3f}")
