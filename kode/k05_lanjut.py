"""Bab 5: titik awal k-means, pengelompokan bertingkat, Gibbs, NMF, dan jumlah topik."""
import numpy as np, warnings
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from data_smsa import latih
warnings.filterwarnings("ignore")

henti = StopWordRemoverFactory().get_stop_words() + [
    "yang", "nya", "banget", "sangat", "saja", "sekali", "sudah",
    "juga", "ada", "dan", "di", "ke", "itu", "ini", "untuk", "dengan"]
opsi = dict(stop_words=henti, min_df=20, max_df=0.3,
            token_pattern=r"[a-z]{3,}")
vt = TfidfVectorizer(sublinear_tf=True, **opsi)
X = vt.fit_transform(latih.teks); kata = vt.get_feature_names_out()
Z = normalize(TruncatedSVD(100, random_state=42).fit_transform(X))

print("[1] Titik awal k-means, k=8, 20 kali percobaan")
for cara in ("random", "k-means++"):
    m = [KMeans(8, init=cara, n_init=1, random_state=s).fit(Z)
         for s in range(20)]
    I = np.array([a.inertia_ for a in m])
    print(f"{cara:<10} terbaik={I.min():.0f} rata-rata={I.mean():.0f} "
          f"terburuk={I.max():.0f} putaran={np.mean([a.n_iter_ for a in m]):.0f}")

print("\n[2] Pengelompokan bertingkat")
contoh = ["ayam goreng enak", "ayam bakar enak", "nasi goreng enak",
          "sinyal internet lambat", "internet sering putus", "sinyal sering hilang"]
V = TfidfVectorizer().fit_transform(contoh).toarray()
print("Jarak kosinus:"); print((1 - V @ V.T).round(2))
for a, b, d, n in linkage(V, "average", metric="cosine"):
    print(f"gabung {int(a)} dan {int(b)} pada jarak {d:.2f}, anggota {int(n)}")
print("Dua gugus:", fcluster(linkage(V, "average", metric="cosine"), 2, "maxclust"))

print("\n[3] LDA dengan pengambilan sampel Gibbs")
def gibbs(dok, k, alfa=0.1, beta=0.1, putaran=200, benih=0):
    acak = np.random.default_rng(benih)
    kosa = sorted({w for d in dok for w in d}); V = len(kosa)
    D = [[kosa.index(w) for w in d] for d in dok]
    topik = [[int(acak.integers(k)) for _ in d] for d in D]
    ndt, ntw = np.zeros((len(D), k)), np.zeros((k, V))
    for i, d in enumerate(D):
        for w, t in zip(d, topik[i]): ndt[i, t] += 1; ntw[t, w] += 1
    for _ in range(putaran):
        for i, d in enumerate(D):
            for j, w in enumerate(d):
                t = topik[i][j]; ndt[i, t] -= 1; ntw[t, w] -= 1
                p = (ndt[i] + alfa) * (ntw[:, w] + beta) / (ntw.sum(1) + V*beta)
                t = int(acak.choice(k, p=p / p.sum()))
                topik[i][j] = t; ndt[i, t] += 1; ntw[t, w] += 1
    theta = (ndt + alfa) / (ndt + alfa).sum(1, keepdims=True)
    phi = (ntw + beta) / (ntw + beta).sum(1, keepdims=True)
    return kosa, theta, phi

dok = [s.split() for s in contoh + ["ayam enak sinyal lambat"]]
kosa, theta, phi = gibbs(dok, 2)
for t in range(2):
    a = np.argsort(-phi[t])[:4]
    print(f"topik {t+1}:", ", ".join(f"{kosa[i]} {phi[t, i]:.2f}" for i in a))
for d, th in zip(dok, theta): print(f"  {' '.join(d):<26} {th.round(2)}")

print("\n[4] NMF dengan pembaruan perkalian")
A = np.array([[3, 2, 0, 0], [2, 1, 0, 0], [0, 0, 2, 3], [1, 1, 1, 1.]])
acak = np.random.default_rng(0); W, H = acak.random((4, 2)), acak.random((2, 4))
for n in range(201):
    if n in (0, 1, 5, 20, 200): print(f"putaran {n:>3}: galat={np.linalg.norm(A - W @ H):.3f}")
    H *= (W.T @ A) / (W.T @ W @ H + 1e-9); W *= (A @ H.T) / (W @ H @ H.T + 1e-9)
print("W =", (W * H.sum(1)).round(2).tolist()); print("H =", (H / H.sum(1, keepdims=True)).round(2).tolist())

print("\n[5] Jumlah topik NMF, koherensi, dan kestabilan")
C = CountVectorizer(vocabulary=vt.vocabulary_, token_pattern=r"[a-z]{3,}").fit_transform(latih.teks)
B = (C > 0).astype(float); df = np.asarray(B.sum(0)).ravel(); ko = (B.T @ B).toarray(); D = B.shape[0]
def npmi(ids):
    h = []
    for a in range(len(ids)):
        for b in range(a):
            p = ko[ids[a], ids[b]] / D
            h.append(-1 if p == 0 else np.log(p*D*D/(df[ids[a]]*df[ids[b]])) / -np.log(p))
    return np.mean(h)
def atas(k, s):
    m = NMF(k, init="random", random_state=s, max_iter=400).fit(X)
    return [set(np.argsort(-t)[:10]) for t in m.components_], [list(np.argsort(-t)[:7]) for t in m.components_]
for k in (4, 8, 12, 16, 24):
    R = [atas(k, s) for s in range(3)]
    sama = [np.mean([max(len(a & b) / len(a | b) for b in R[j][0]) for a in R[i][0]])
            for i in range(3) for j in range(3) if i != j]
    print(f"k={k:>2}  NPMI={np.mean([npmi(a) for r in R for a in r[1]]):.3f}  kestabilan={np.mean(sama):.2f}")

print("\n[6] Topik dominan dan sentimen")
m = NMF(8, random_state=42, max_iter=400); W = m.fit_transform(X); dom = W.argmax(1)
for t in range(8):
    p = latih.label[dom == t].value_counts(normalize=True)
    print(f"topik {t+1}: n={(dom==t).sum():>4}  positif={p.get('positive',0):.0%} netral={p.get('neutral',0):.0%} "
          f"negatif={p.get('negative',0):.0%}  {' '.join(kata[np.argsort(-m.components_[t])[:3]])}")
km = KMeans(8, n_init=5, random_state=42).fit(Z).labels_
for nama, g in (("NMF", dom), ("K-means", km)):
    murni = sum(latih.label[g == j].value_counts().max() for j in range(8)) / len(g)
    print(f"{nama:<8} kemurnian={murni:.3f} NMI={normalized_mutual_info_score(latih.label, g):.3f} "
          f"ARI={adjusted_rand_score(latih.label, g):.3f}")
print("bagian label terbesar", round(latih.label.value_counts(normalize=True).max(), 3))
