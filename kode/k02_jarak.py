import re
from collections import Counter
from data_smsa import latih

def jarak(a, b):
    """Jarak Levenshtein dengan pemrograman dinamis."""
    baris = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        baru = [i]
        for j, y in enumerate(b, 1):
            baru.append(min(baris[j] + 1,           # hapus
                            baru[j-1] + 1,          # sisip
                            baris[j-1] + (x != y))) # ganti
        baris = baru
    return baris[-1]

print("jarak(cepet, cepat) =", jarak("cepet", "cepat"))
print("jarak(bgus, bagus)  =", jarak("bgus", "bagus"))
print("jarak(makan, minum) =", jarak("makan", "minum"))

frek = Counter(re.findall(r"[a-z]+", " ".join(latih.teks).lower()))
kamus = [w for w, c in frek.items() if c >= 50 and len(w) > 2]
print("Ukuran kamus:", len(kamus))

def koreksi(kata, maks=2):
    calon = [(jarak(kata, w), -frek[w], w) for w in kamus
             if abs(len(w) - len(kata)) <= maks]
    return [(w, d, -f) for d, f, w in sorted(calon) if d <= maks][:3]

for kata in ["pelayana", "makanana", "enk", "restorant", "tmpat"]:
    print(f"{kata:<10}", koreksi(kata))
