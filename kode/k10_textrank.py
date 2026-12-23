import re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def pagerank(W, d=0.85, galat=1e-8):
    n = len(W); k = W.sum(1, keepdims=True)
    M = np.divide(W, k, out=np.full_like(W, 1/n), where=k > 0)
    s = np.full(n, 1/n); langkah = 0
    while True:
        b = (1 - d)/n + d * s @ M; langkah += 1
        if abs(b - s).sum() < galat: return b, langkah
        s = b

# contoh kecil: tiga kalimat
W = np.array([[0, .5, .2], [.5, 0, .4], [.2, .4, 0]])
print("Skor contoh:", pagerank(W)[0].round(3))

teks = open("../data/artikel_ringkas.txt", encoding="utf-8").read()
judul, isi = teks.split("\n", 1)
kal = re.split(r"(?<=[.])\s+", re.sub(r"\s+", " ", isi).strip())
X = TfidfVectorizer(sublinear_tf=True).fit_transform(kal)
W = (X @ X.T).toarray(); np.fill_diagonal(W, 0)
skor, n = pagerank(W)
print(f"{len(kal)} kalimat, konvergen dalam {n} langkah")
for i in np.argsort(-skor):
    print(f"  {i+1:>2}. {skor[i]:.3f}  {kal[i][:60]}...")

def rouge(kand, acuan, n):
    g = lambda t: [tuple(w[i:i+n]) for w in
                   [re.findall(r"\w+", t.lower())]
                   for i in range(len(w)-n+1)]
    from collections import Counter
    K, A = Counter(g(kand)), Counter(g(acuan))
    s = sum((K & A).values())
    p, r = s / sum(K.values()), s / sum(A.values())
    return 2*p*r/(p+r) if s else 0

acuan = open("../data/artikel_acuan.txt", encoding="utf-8").read()
rng = np.random.default_rng(42)
pilih = {"TextRank": np.sort(np.argsort(-skor)[:3]),
         "Tiga kalimat pertama": range(3)}
for nama, ids in pilih.items():
    r = " ".join(kal[i] for i in ids)
    print(f"{nama:<21} ROUGE-1={rouge(r, acuan, 1):.3f}  "
          f"ROUGE-2={rouge(r, acuan, 2):.3f}")
acak = [" ".join(kal[i] for i in np.sort(rng.choice(len(kal), 3, False)))
        for _ in range(200)]
print(f"{'Acak (200 kali)':<21} "
      f"ROUGE-1={np.mean([rouge(a, acuan, 1) for a in acak]):.3f}  "
      f"ROUGE-2={np.mean([rouge(a, acuan, 2) for a in acak]):.3f}")
