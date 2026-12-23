import re, time
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from data_smsa import latih, uji

stem = lru_cache(None)(StemmerFactory().create_stemmer().stem)
henti = set(StopWordRemoverFactory().get_stop_words())
NEGASI = {"tidak", "bukan", "belum", "jangan", "tanpa", "kurang"}

kata = lambda t: re.findall(r"\w+", t.lower())
resep = {
    "Tanpa prapemrosesan": lambda t: t.split(),
    "Kata saja":           kata,
    "Tanpa stopword":      lambda t: [w for w in kata(t)
                                      if w not in henti],
    "Stopword, negasi tetap": lambda t: [w for w in kata(t)
                               if w not in henti or w in NEGASI],
    "Stemming":            lambda t: [stem(w) for w in kata(t)],
    "Stemming + stopword": lambda t: [stem(w) for w in kata(t)
                                      if w not in henti],
}
for nama, f in resep.items():
    t0 = time.time()
    v = TfidfVectorizer(analyzer=lambda t: (lambda k: k + [
        a + " " + b for a, b in zip(k, k[1:])])(f(t)),
        min_df=2, sublinear_tf=True)
    X, Z = v.fit_transform(latih.teks), v.transform(uji.teks)
    p = LinearSVC(class_weight="balanced").fit(
        X, latih.label).predict(Z)
    print(f"{nama:<23} fitur={X.shape[1]:>6}  "
          f"akurasi={accuracy_score(uji.label, p):.3f}  "
          f"F1={f1_score(uji.label, p, average='macro'):.3f}  "
          f"{time.time()-t0:.0f} dtk", flush=True)
