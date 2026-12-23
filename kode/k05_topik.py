import re, numpy as np
from sklearn.feature_extraction.text import (CountVectorizer,
                                             TfidfVectorizer)
from sklearn.decomposition import (TruncatedSVD, NMF,
                                   LatentDirichletAllocation)
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory)
from data_smsa import latih

henti = StopWordRemoverFactory().get_stop_words() + [
    "yang", "nya", "banget", "sangat", "saja", "sekali", "sudah",
    "juga", "ada", "dan", "di", "ke", "itu", "ini", "untuk", "dengan"]
opsi = dict(stop_words=henti, min_df=20, max_df=0.3,
            token_pattern=r"[a-z]{3,}")
vt = TfidfVectorizer(sublinear_tf=True, **opsi)
X = vt.fit_transform(latih.teks)
kata = vt.get_feature_names_out()
print("Matriks:", X.shape)

# 1. LSA, lalu k-means
svd = TruncatedSVD(100, random_state=42)
Z = normalize(svd.fit_transform(X))
print(f"Ragam terjelaskan 100 komponen: "
      f"{svd.explained_variance_ratio_.sum():.1%}")
for k in (4, 6, 8, 10, 15, 20):
    km = KMeans(k, n_init=5, random_state=42).fit(Z)
    s = silhouette_score(Z, km.labels_, sample_size=3000,
                         random_state=42)
    print(f"k={k:>2}  inersia={km.inertia_:.0f}  siluet={s:.3f}")

# 2. Topik: LDA pada hitungan, NMF pada TF-IDF
vc = CountVectorizer(**opsi)
C = vc.fit_transform(latih.teks)
B = (C > 0).astype(float)
df = np.asarray(B.sum(0)).ravel(); ko = (B.T @ B).toarray()
D = C.shape[0]

def npmi(ids):
    nilai = []
    for a in range(len(ids)):
        for b in range(a):
            i, j = ids[a], ids[b]; p = ko[i, j] / D
            nilai.append(-1 if p == 0 else np.log(
                p * D * D / (df[i] * df[j])) / -np.log(p))
    return np.mean(nilai)

for nama, m, M in [
    ("LDA", LatentDirichletAllocation(8, random_state=42,
                                      max_iter=20), C),
    ("NMF", NMF(8, random_state=42, max_iter=400), X)]:
    W = m.fit_transform(M)
    atas = [np.argsort(-t)[:7] for t in m.components_]
    print(f"\n{nama}: koherensi NPMI rata-rata = "
          f"{np.mean([npmi(a) for a in atas]):.3f}")
    for t, a in enumerate(atas):
        print(f"  {t+1}. {' '.join(kata[a])}  ({npmi(a):.2f})")
