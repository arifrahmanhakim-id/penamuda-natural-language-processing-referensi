import math, re
from collections import Counter, defaultdict
from data_smsa import latih, uji

tok = lambda t: re.findall(r"[a-z]+", t.lower())
frek = Counter(w for t in latih.teks for w in tok(t))
V = {w for w, c in frek.items() if c > 1} | {"<unk>", "</s>"}
def kal(t, n):
    return ["<s>"] * (n-1) + [w if w in V else "<unk>"
                              for w in tok(t)] + ["</s>"]

H = {n: Counter() for n in (1, 2, 3)}          # hitungan n-gram
R = {n: Counter() for n in (1, 2, 3)}          # hitungan riwayat
for t in latih.teks:
    for n in H:
        k = kal(t, n)
        for i in range(n-1, len(k)):
            g = tuple(k[i-n+1:i+1]); H[n][g] += 1; R[n][g[:-1]] += 1
lanjut = Counter(g[1] for g in H[2])           # jenis kata pendahulu
jenis = Counter(g[0] for g in H[2])            # jenis kata lanjutan

def laplace(n):
    return lambda g: (H[n][g[-n:]] + 1) / (R[n][g[-n:-1]] + len(V))
def ml(n, g):
    r = R[n][g[-n:-1]]
    return H[n][g[-n:]] / r if r else 0
uni = lambda g: (H[1][g[-1:]] + 1) / (R[1][()] + len(V))
def interpolasi(g, l=(0.2, 0.5, 0.3)):
    return l[0]*uni(g) + l[1]*ml(2, g) + l[2]*ml(3, g)
def kneser_ney(g, d=0.75):
    a, w = g[-2], g[-1]
    pk = (lanjut[w] + 0.1) / (len(H[2]) + 0.1 * len(V))
    r = R[2][(a,)]
    if not r: return pk
    return max(H[2][(a, w)] - d, 0) / r + d * jenis[a] / r * pk

def perplexity(p, data):
    s = n = 0
    for t in data.teks:
        k = kal(t, 3)
        for i in range(2, len(k)):
            s -= math.log(p(tuple(k[i-2:i+1]))); n += 1
    return math.exp(s / n)

print("Kosakata:", len(V), "| jenis bigram:", len(H[2]),
      "| jenis trigram:", len(H[3]))
baru = [g for t in uji.teks for k in [kal(t, 3)]
        for g in zip(k, k[1:], k[2:])]
print(f"Trigram uji yang belum pernah dilihat: "
      f"{sum(H[3][g] == 0 for g in baru)/len(baru):.1%}")
for nama, p in [("Unigram", uni), ("Bigram Laplace", laplace(2)),
                ("Trigram Laplace", laplace(3)),
                ("Interpolasi 1-2-3", interpolasi),
                ("Bigram Kneser-Ney", kneser_ney)]:
    print(f"{nama:<18} latih={perplexity(p, latih):>7.1f}  "
          f"uji={perplexity(p, uji):>7.1f}")
print("Sering vs bebas menyambung:",
      [(w, H[1][(w,)], lanjut[w]) for w in ("bandung", "murah")])
