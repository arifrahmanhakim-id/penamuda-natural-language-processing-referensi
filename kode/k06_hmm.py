import numpy as np
from collections import Counter, defaultdict
from data_label import baca_kalimat

latih = baca_kalimat("../data/posp_train.txt")
uji = baca_kalimat("../data/posp_test.txt")
rapi = lambda K: [[(w.lower(), t[2:]) for w, t in k] for k in K]
latih, uji = rapi(latih), rapi(uji)
tag = sorted({t for k in latih for _, t in k})
T = len(tag); ke = {t: i for i, t in enumerate(tag)}
frek = Counter(w for k in latih for w, _ in k)

emisi = defaultdict(lambda: np.zeros(T))
A = np.full((T + 1, T), 0.1)          # baris terakhir = awal kalimat
akhir = defaultdict(lambda: np.full(T, 0.01))
for k in latih:
    lalu = T
    for w, t in k:
        i = ke[t]; emisi[w][i] += 1; A[lalu, i] += 1; lalu = i
        if frek[w] <= 2:              # kata langka: belajar akhiran
            for n in (1, 2, 3): akhir[w[-n:]][i] += 1
jumlah = sum(emisi.values())
A = np.log(A / A.sum(1, keepdims=True))

def log_emisi(w):
    if w in frek:
        return np.log((emisi[w] + 1e-6) / jumlah)
    for n in (3, 2, 1):               # kata baru: pakai akhiran
        if w[-n:] in akhir:
            p = akhir[w[-n:]]; return np.log(p / p.sum() / jumlah)
    return np.log(1 / jumlah)

def viterbi(kata):
    d = A[T] + log_emisi(kata[0]); jejak = []
    for w in kata[1:]:
        M = d[:, None] + A[:T]        # dari tag i ke tag j
        jejak.append(M.argmax(0)); d = M.max(0) + log_emisi(w)
    j = [int(d.argmax())]
    for b in reversed(jejak): j.append(int(b[j[-1]]))
    return [tag[i] for i in reversed(j)]

umum = Counter(t for k in latih for _, t in k).most_common(1)[0][0]
dasar = lambda ks: [tag[emisi[w].argmax()] if w in frek else umum
                    for w in ks]
print(f"{len(latih)} kalimat latih, {len(uji)} uji, {T} kelas kata")
for nama, f in [("Tag tersering", dasar), ("HMM + Viterbi", viterbi)]:
    b = n = bb = nb = 0
    for k in uji:
        for (w, t), p in zip(k, f([w for w, _ in k])):
            n += 1; b += p == t
            if w not in frek: nb += 1; bb += p == t
    print(f"{nama:<14} akurasi={b/n:.3f}  "
          f"kata baru={bb/nb:.3f} ({nb} token)")
s = "ibu membeli tiga ekor ayam di pasar .".split()
print(list(zip(s, viterbi(s))))
