"""Bab 3: varian bobot, peringkat hasil, pencirian hash, pemampatan indeks, dan jarak di ruang besar."""
import re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from data_uji import UJI
from data_smsa import latih, uji
f1 = lambda p: f1_score(uji.label, p, average="macro")

kal = [b.strip() for b in open("../data/panduan_akademik_fiktif.txt", encoding="utf-8") if b.strip() and not b.startswith(("PANDUAN", "BAB"))]
def ukur(V, ubah=lambda M: M):
    K = ubah(V.fit_transform(kal)); Q = ubah(V.transform([t for t, _, _ in UJI])); S = np.asarray((Q @ K.T).todense() if hasattr(Q, "todense") else Q @ K.T)
    R = []
    for s, (_, bukti, _) in zip(S, UJI):
        u = np.argsort(-s, kind="stable"); R.append(next(i for i, j in enumerate(u, 1) if bukti.lower() in kal[j].lower()))
    R = np.array(R); return f"Hit@1={np.mean(R == 1):.2f} Hit@3={np.mean(R <= 3):.2f} MRR={np.mean(1 / R):.3f}"
print(f"[1] {len(kal)} kalimat panduan, {len(UJI)} pertanyaan")
for n, V in [("Biner", CountVectorizer(binary=True)), ("Hitungan", CountVectorizer()), ("Hitungan, norma L2", None), ("TF-IDF", TfidfVectorizer()),
             ("TF-IDF, log TF", TfidfVectorizer(sublinear_tf=True)), ("TF-IDF tanpa norma", TfidfVectorizer(norm=None)),
             ("TF-IDF huruf 3-5", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))]:
    print(f"{n:<20}", ukur(V) if V else ukur(TfidfVectorizer(use_idf=False)))
for k in (5, 10, 20, 40):
    svd = TruncatedSVD(k, random_state=0); V = TfidfVectorizer(sublinear_tf=True); svd.fit(V.fit_transform(kal))
    print(f"LSA {k:>2} komponen     ", ukur(V, lambda M: normalize(svd.transform(M))))

print("\n[2] Pencirian hash pada SmSA")
C = CountVectorizer(ngram_range=(1, 2)).fit(latih.teks); n = len(C.vocabulary_)
for b in (8, 10, 12, 14, 16, 18):
    V = HashingVectorizer(n_features=2**b, ngram_range=(1, 2)); p = LinearSVC(class_weight="balanced").fit(V.transform(latih.teks), latih.label).predict(V.transform(uji.teks))
    isi = len(set(HashingVectorizer(n_features=2**b, alternate_sign=False, norm=None, token_pattern=r"(?u)^.*$", lowercase=False).transform(C.vocabulary_).indices))
    print(f"2^{b:<2} = {2**b:>6} kolom  terisi={isi:>6}  term per kolom terisi={n/isi:>6.1f}  F1={f1(p):.3f}")
V = TfidfVectorizer(ngram_range=(1, 2), use_idf=False); p = LinearSVC(class_weight="balanced").fit(V.fit_transform(latih.teks), latih.label).predict(V.transform(uji.teks)); print(f"kosakata utuh {n} kolom F1={f1(p):.3f}")

print("\n[3] Pemampatan indeks terbalik")
def sandi(x):
    h = [x & 127]
    while x := x >> 7: h.insert(0, x & 127)
    h[-1] |= 128; return bytes(h)
idx = {}
for i, t in enumerate(latih.teks):
    for w in set(re.findall(r"\w+", t.lower())): idx.setdefault(w, []).append(i)
kir = sum(map(len, idx.values())); mentah = sum(len(sandi(x)) for d in idx.values() for x in d); beda = sum(len(sandi(b - a)) for d in idx.values() for a, b in zip([0] + d, d))
print(f"{kir} kiriman, 4 bita={kir*4/1e6:.2f} MB, bita berubah={mentah/1e6:.2f} MB, selisih+bita berubah={beda/1e6:.2f} MB")
print("ayam:", idx["ayam"][:5], "selisih:", np.diff([0] + idx["ayam"][:5]).tolist(), "| sandi 300:", [f"{x:08b}" for x in sandi(300)])

print("\n[4] Jarak di ruang berdimensi besar")
r = np.random.default_rng(0)
for d in (2, 10, 100, 1000, 10000):
    X = r.standard_normal((500, d)); q = r.standard_normal(d); j = np.linalg.norm(X - q, axis=1); c = X @ q / np.linalg.norm(X, axis=1) / np.linalg.norm(q)
    print(f"d={d:>5}  terdekat/terjauh={j.min()/j.max():.3f}  simpangan kosinus={c.std():.3f}")
