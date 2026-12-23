import re, time
from collections import defaultdict
from data_smsa import latih

indeks = defaultdict(list)
for i, t in enumerate(latih.teks):
    for w in set(re.findall(r"\w+", t.lower())):
        indeks[w].append(i)           # daftar kiriman, sudah terurut

def irisan(a, b):
    i = j = 0; hasil = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]: hasil.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]: i += 1
        else: j += 1
    return hasil

def cari(kueri):
    daftar = sorted((indeks[w] for w in kueri.split()), key=len)
    hasil = daftar[0]
    for d in daftar[1:]:
        hasil = irisan(hasil, d)
    return hasil

print("Jumlah term:", len(indeks))
for w in ["sate", "ayam", "pedas"]:
    print(f"{w:<6} df={len(indeks[w]):>4}  awal={indeks[w][:5]}")
t0 = time.perf_counter(); h = cari("sate ayam pedas")
t1 = time.perf_counter()
s = [i for i, t in enumerate(latih.teks)
     if {"sate", "ayam", "pedas"} <= set(re.findall(r"\w+", t.lower()))]
t2 = time.perf_counter()
print("Hasil:", h, "| sama dengan pemindaian:", h == s)
print(f"Indeks: {(t1-t0)*1e6:.0f} mikrodetik | "
      f"pemindaian: {(t2-t1)*1e3:.0f} milidetik")
