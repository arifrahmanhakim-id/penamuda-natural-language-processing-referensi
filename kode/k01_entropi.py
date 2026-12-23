import math, re
from collections import Counter
from data_smsa import latih

teks = " ".join(latih.teks).lower()
huruf = re.sub(r"[^a-z ]", "", teks)
huruf = re.sub(r" +", " ", huruf)

def entropi(hitungan):
    n = sum(hitungan.values())
    return -sum(c/n * math.log2(c/n) for c in hitungan.values())

print("Jumlah karakter:", len(huruf))
print(f"Seragam (27 simbol): {math.log2(27):.3f} bit")
H = [0.0]
for n in range(1, 6):
    blok = Counter(huruf[i:i+n] for i in range(len(huruf)-n+1))
    H.append(entropi(blok))
    print(f"H(huruf | {n-1} huruf sebelumnya) = {H[n]-H[n-1]:.3f} bit")

frek = Counter(huruf).most_common(6)
print("Tersering:", [(h, round(c/len(huruf), 3)) for h, c in frek])
