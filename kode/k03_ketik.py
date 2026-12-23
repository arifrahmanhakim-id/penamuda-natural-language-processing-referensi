import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC
from data_smsa import latih, uji

HURUF = "abcdefghijklmnopqrstuvwxyz"
def salah_ketik(teks, p, acak):
    """Dengan peluang p, setiap kata mengalami satu galat ketik."""
    hasil = []
    for w in teks.split():
        if len(w) > 3 and acak.random() < p:
            i = acak.randrange(len(w) - 1); j = acak.randrange(4)
            w = [w[:i] + w[i+1:],                         # hilang
                 w[:i] + acak.choice(HURUF) + w[i:],      # sisip
                 w[:i] + acak.choice(HURUF) + w[i+1:],    # ganti
                 w[:i] + w[i+1] + w[i] + w[i+2:]][j]      # tukar
        hasil.append(w)
    return " ".join(hasil)

kata = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
huruf = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                min_df=3, sublinear_tf=True)
fitur = {"Kata": kata(), "Huruf": huruf(), "Gabungan": make_union(kata(), huruf())}
for nama, v in fitur.items():
    m = make_pipeline(v, LinearSVC(class_weight="balanced"))
    m.fit(latih.teks, latih.label); s = []
    for p in (0, 0.1, 0.2, 0.3, 0.5):
        acak = random.Random(0)
        U = [salah_ketik(t, p, acak) for t in uji.teks]
        s.append(f1_score(uji.label, m.predict(U), average="macro"))
    print(f"{nama:<9} fitur={m[0].transform(['a']).shape[1]:>7,}  F1:",
          " ".join(f"{x:.3f}" for x in s))
print(salah_ketik("pelayanan restoran ini sangat memuaskan", 0.9, random.Random(1)))
