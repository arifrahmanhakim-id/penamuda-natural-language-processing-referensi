import math
from collections import defaultdict

# Tata bahasa probabilistik kecil dalam bentuk normal Chomsky
BINER = [("K", "FN", "FV", 1.0),
         ("FN", "FN", "FP", 0.2), ("FN", "N", "FN", 0.2),
         ("FV", "V", "FN", 0.7), ("FV", "FV", "FP", 0.3),
         ("FP", "P", "FN", 1.0)]
KATA = {"saya": [("FN", 0.2)], "pria": [("FN", 0.2), ("N", 0.5)],
        "teropong": [("FN", 0.2), ("N", 0.5)],
        "melihat": [("V", 1.0)], "dengan": [("P", 1.0)]}

def cky(kata):
    n = len(kata); T = defaultdict(list)      # (i, j, simbol) -> [(p, pohon)]
    for i, w in enumerate(kata):
        for s, p in KATA[w]: T[i, i+1, s].append((p, f"[{s} {w}]"))
    for lebar in range(2, n + 1):
        for i in range(n - lebar + 1):
            j = i + lebar
            for k in range(i + 1, j):         # titik potong
                for a, b, c, p in BINER:
                    for pb, tb in T[i, k, b]:
                        for pc, tc in T[k, j, c]:
                            T[i, j, a].append((p*pb*pc, f"[{a} {tb} {tc}]"))
    return sorted(T[0, n, "K"], reverse=True), T

kal = "saya melihat pria dengan teropong".split()
pohon, T = cky(kal)
for p, t in pohon: print(f"{p:.6f}  {t}")
Z = sum(p for p, _ in pohon)
print("peluang relatif:", [round(p / Z, 3) for p, _ in pohon])
print("sel terisi:", sorted({(i, j, s) for (i, j, s), v in T.items()
                             if v and j-i > 1}))
from math import comb                        # banyaknya pohon biner (Catalan)
print([comb(2*n, n) // (n+1) for n in range(1, 11)])
