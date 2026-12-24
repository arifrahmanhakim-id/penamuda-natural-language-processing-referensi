import numpy as np, joblib
from scipy.stats import norm
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import make_pipeline
from data_smsa import latih, uji

baru = joblib.load("model_sentimen.joblib")
lama = make_pipeline(CountVectorizer(min_df=2), MultinomialNB()).fit(latih.teks, latih.label)
a, b = lama.predict(uji.teks), baru.predict(uji.teks); y = uji.label.values
print(f"rilis bayangan: sepakat {np.mean(a == b):.1%}; saat berbeda, lama benar "
      f"{np.sum((a != b) & (a == y))}, baru benar {np.sum((a != b) & (b == y))}, "
      f"keduanya salah {np.sum((a != b) & (a != y) & (b != y))}")
def uji_z(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2); se = np.sqrt(p*(1-p)*(1/n1 + 1/n2))
    return (x2/n2 - x1/n1) / se
z = uji_z(40, 2000, 9, 200); print(f"kenari: 2,0% lawan 4,5%, z={z:.2f}, p={2*norm.sf(z):.3f}")
# mengintip berulang kali menaikkan alarm palsu walaupun kedua versi sama
g = np.random.default_rng(0); n = 2000
for kali in (1, 5, 10, 20):
    titik = np.linspace(n//kali, n, kali).astype(int); salah = 0
    for _ in range(4000):
        A, B = np.cumsum(g.random(n) < .05), np.cumsum(g.random(n) < .05)
        salah += any(abs(uji_z(A[t-1], t, B[t-1], t)) > 1.96 for t in titik if A[t-1] + B[t-1])
    print(f"diperiksa {kali:>2} kali: alarm palsu {salah/4000:.1%}")
