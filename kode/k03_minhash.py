import re, zlib
import numpy as np
from collections import defaultdict
from data_smsa import latih

rng = np.random.default_rng(42)
P, K = 2**31 - 1, 100
a, b = rng.integers(1, P, K), rng.integers(0, P, K)

def sirap(t, n=3):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i+n]) for i in range(max(1, len(w)-n+1))}

def tanda(himpunan):
    x = np.array([zlib.crc32(s.encode()) % P for s in himpunan])
    return ((a[:, None] * x + b[:, None]) % P).min(axis=1)

jaccard = lambda A, B: len(A & B) / len(A | B)
S = [sirap(t) for t in latih.teks]
T = np.array([tanda(s) for s in S])

# LSH: 100 baris tanda tangan = 20 pita x 5 baris
ember = defaultdict(list)
for p in range(20):
    for i, t in enumerate(T[:, p*5:p*5+5]):
        ember[(p, t.tobytes())].append(i)
calon = {(e[i], e[j]) for e in ember.values()
         for i in range(len(e)) for j in range(i+1, len(e))}
n = len(S)
print(f"Semua pasangan: {n*(n-1)//2:,} | calon LSH: {len(calon):,}")
mirip = [(jaccard(S[i], S[j]), (T[i] == T[j]).mean(), i, j)
         for i, j in calon]
kuat = sorted([m for m in mirip if m[0] >= 0.6], reverse=True)
print("Pasangan dengan Jaccard >= 0,6:", len(kuat))
print("  di antaranya identik:", sum(m[0] == 1 for m in kuat))
for J, taksir, i, j in [m for m in kuat if m[0] < 1][:3]:
    print(f"J={J:.2f} taksiran={taksir:.2f}")
    print("  ", latih.teks[i][:62]); print("  ", latih.teks[j][:62])
