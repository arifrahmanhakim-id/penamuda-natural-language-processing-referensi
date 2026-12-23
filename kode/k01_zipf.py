import re, numpy as np
from collections import Counter
from data_smsa import latih

token = re.findall(r"[a-z]+", " ".join(latih.teks).lower())
f = np.array(sorted(Counter(token).values(), reverse=True))
r = np.arange(1, len(f) + 1)
print("N =", len(token), "| V =", len(f))
print("Muncul sekali:", (f == 1).sum(), f"({(f == 1).mean():.1%})")
for k in (10, 100, 1000):
    print(f"{k:>4} kata teratas = {f[:k].sum()/f.sum():.1%} token")

for a, b in [(1, 100), (100, 1000), (1000, 10000)]:
    m, c = np.polyfit(np.log(r[a-1:b]), np.log(f[a-1:b]), 1)
    print(f"alpha pada peringkat {a}-{b}: {-m:.2f}")

n = np.array([10**3, 10**4, 10**5, len(token)])
V = np.array([len(set(token[:i])) for i in n])
beta, logK = np.polyfit(np.log(n), np.log(V), 1)
print("Heaps:", list(zip(n.tolist(), V.tolist())))
print(f"K = {np.exp(logK):.1f}, beta = {beta:.3f}")
print("titik:", [(int(i), int(f[i-1])) for i in
      (1,2,3,5,10,20,50,100,200,500,1000,2000,5000,10000)])
