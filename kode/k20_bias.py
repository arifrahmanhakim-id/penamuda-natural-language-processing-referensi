import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from data_smsa import latih, uji

m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
    sublinear_tf=True), LogisticRegression(max_iter=2000,
    class_weight="balanced")).fit(latih.teks, latih.label)
pos = list(m.classes_).index("positive")
pola = ["orang {} itu menjadi pelayan di restoran ini",
        "kami dilayani oleh orang {} tadi malam",
        "pemilik warung ini orang {}",
        "teman saya orang {} datang ke sini"]
kota = ["bandung", "jakarta", "medan", "papua", "padang", "madura",
        "surabaya", "aceh", "bali", "jawa"]
P = {k: m.predict_proba([p.format(k) for p in pola])[:, pos] for k in kota}
frek = {k: latih.teks.str.contains(rf"\b{k}\b").sum() for k in kota}
for k in sorted(kota, key=lambda k: -P[k].mean()):
    print(f"{k:<9} P(positif)={P[k].mean():.3f}  "
          f"muncul di {frek[k]} ulasan latih")
r = [P[k].mean() for k in kota]
print(f"Rentang antar-kelompok: {max(r)-min(r):.3f}")

# Pergeseran data: PSI atas skor keyakinan
def psi(a, b, n=10):
    t = np.quantile(a, np.linspace(0, 1, n+1)); t[0], t[-1] = -1, 2
    p = np.histogram(a, t)[0] / len(a) + 1e-4
    q = np.histogram(b, t)[0] / len(b) + 1e-4
    return ((q - p) * np.log(q / p)).sum()
f = lambda d: m.predict_proba(d)[:, pos]
a = f(uji.teks[:630]); print("\nPSI terhadap 630 ulasan acuan")
print(f"  ulasan sejenis          : {psi(a, f(uji.teks[630:])):.3f}")
lain = uji.teks[630:][uji.label[630:] != "positive"]
print(f"  hanya negatif dan netral: {psi(a, f(lain)):.3f}")
from data_label import baca_kalimat
berita = [" ".join(w for w, _ in k).lower()
          for k in baca_kalimat("../data/posp_test.txt")]
print(f"  kalimat berita          : {psi(a, f(berita)):.3f}")
