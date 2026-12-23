import math, re
from collections import Counter
from data_smsa import latih, uji
from data_ud import baca_ud

tok = lambda t: re.findall(r"[a-z]+", t.lower())
UD = {b: [w for k in baca_ud(b) for t in k for w in tok(t["kata"])]
      for b in ("train", "test")}
korpus = {
    "Ulasan (latih)": [w for t in latih.teks for w in tok(t)],
    "Ulasan (uji)": [w for t in uji.teks for w in tok(t)],
    "Berita/ensiklopedia": UD["train"],
    "Panduan akademik": tok(open("../data/panduan_akademik_fiktif.txt",
                                 encoding="utf-8").read())}

def js(a, b):
    """Divergensi Jensen-Shannon dalam bit (0 = sama, 1 = terpisah)."""
    A, B = Counter(a), Counter(b); s = 0
    for w in A.keys() | B.keys():
        p, q = A[w] / len(a), B[w] / len(b); m = (p + q) / 2
        s += (p * math.log2(p / m) if p else 0) / 2
        s += (q * math.log2(q / m) if q else 0) / 2
    return s

acuan = korpus["Ulasan (latih)"]; V = set(acuan)
for nama, k in korpus.items():
    baru = sum(w not in V for w in k) / len(k)
    print(f"{nama:<20} token={len(k):>7,}  TTR(5000)="
          f"{len(set(k[:5000]))/len(k[:5000]):.3f}  kata asing={baru:.1%}"
          f"  JS={js(acuan, k):.3f}")
B = set(UD["train"])
print(f"Kata asing teks UD uji terhadap UD latih: "
      f"{sum(w not in B for w in UD['test'])/len(UD['test']):.1%}")
