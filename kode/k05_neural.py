import re, numpy as np
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory)
from data_smsa import latih

E = np.load("emb_smsa.npz")["X"]                 # embedding kalimat, 384 dimensi
henti = StopWordRemoverFactory().get_stop_words() + [
    "yang", "nya", "banget", "sangat", "saja", "sekali", "sudah",
    "juga", "ada", "dan", "di", "ke", "itu", "ini", "untuk", "dengan"]
vc = CountVectorizer(stop_words=henti, min_df=20, max_df=0.3,
                     token_pattern=r"[a-z]{3,}")
C = vc.fit_transform(latih.teks); kata = vc.get_feature_names_out()
B = (C > 0).astype(float); df = np.asarray(B.sum(0)).ravel()
ko = (B.T @ B).toarray(); D = C.shape[0]

def npmi(ids):
    s = []
    for a in range(len(ids)):
        for b in range(a):
            i, j = ids[a], ids[b]; p = ko[i, j] / D
            s.append(-1 if p == 0 else np.log(
                p * D * D / (df[i] * df[j])) / -np.log(p))
    return np.mean(s)

def ctfidf(label):
    """TF-IDF tingkat kelompok: setiap kelompok dianggap satu dokumen."""
    T = np.vstack([np.asarray(C[label == k].sum(0)) for k in range(label.max()+1)])
    tf = T / T.sum(1, keepdims=True)
    return tf * np.log(1 + T.sum() / T.shape[0] / T.sum(0))

for seed in (0, 1, 2):
    Z = TruncatedSVD(50, random_state=0).fit_transform(E)
    lab = KMeans(8, n_init=5, random_state=seed).fit_predict(Z)
    W = ctfidf(lab); atas = [np.argsort(-w)[:7] for w in W]
    print(f"benih {seed}: NPMI = {np.mean([npmi(a) for a in atas]):.3f}")
    if seed == 0:
        L0 = lab
        for k, a in enumerate(atas):
            s = latih.label[lab == k].value_counts(normalize=True)
            print(f"  {k+1}. n={np.sum(lab==k):>4} {' '.join(kata[a])}"
                  f"  ({npmi(a):.2f}; {s.index[0]} {s.iloc[0]:.0%})")
    else:
        print(f"  kesepakatan dengan benih 0: ARI={adjusted_rand_score(L0, lab):.2f}")
