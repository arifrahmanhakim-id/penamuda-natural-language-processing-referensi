import re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from data_smsa import latih, uji

v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X, Z = v.fit_transform(latih.teks), v.transform(uji.teks)
m = LinearSVC(class_weight="balanced").fit(X, latih.label)
f = v.get_feature_names_out()
for c, w in zip(m.classes_, m.coef_):
    print(f"{c:<9}", ", ".join(f"{f[i]} ({w[i]:.1f})" for i in np.argsort(-w)[:8]))

S = m.decision_function(Z); p = m.classes_[S.argmax(1)]
salah = p != uji.label.values
print(f"\nSalah: {salah.sum()} dari {len(uji)}")
uji["n"] = uji.teks.str.split().str.len()
ciri = {"Semua": np.ones(len(uji), bool),
        "Panjang <= 10 kata": (uji.n <= 10).values,
        "Panjang > 30 kata": (uji.n > 30).values,
        "Memuat negasi": uji.teks.str.contains(
            r"\b(?:tidak|bukan|belum|kurang|tak)\b").values,
        "Memuat 'tapi' dsb.": uji.teks.str.contains(
            r"\b(?:tapi|tetapi|namun|sayang|cuma)\b").values}
for nama, s in ciri.items():
    print(f"{nama:<20} n={s.sum():>5}  galat={salah[s].mean():.1%}")

u = np.sort(S, 1); jarak = u[:, -1] - u[:, -2]    # keyakinan kasar
print("\nSalah dengan jarak keputusan terbesar:")
for i in [i for i in np.argsort(-jarak) if salah[i]][:4]:
    print(f"  {uji.label[i]} -> {p[i]} ({jarak[i]:.2f}): {uji.teks[i][:88]}")

i = uji.index[uji.teks.str.contains("tidak") & (uji.n < 14) & ~salah][0]
b = Z[i].tocoo(); k = list(m.classes_).index(p[i])
print("\n" + uji.teks[i], "->", p[i])
for j, x in sorted(zip(b.col, b.data * m.coef_[k][b.col]),
                   key=lambda t: -abs(t[1]))[:6]:
    print(f"  {f[j]:<18} {x:+.3f}")
