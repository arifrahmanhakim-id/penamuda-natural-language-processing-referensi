import re
from collections import Counter
from data_ud import baca_ud

K = baca_ud("train") + baca_ud("dev") + baca_ud("test")
def frasa(k, i):
    """Rangkaian nama diri/nomina yang bergantung langsung pada kata ke-i."""
    ids = {i} | {j for j, t in enumerate(k, 1) if t["induk"] == i
                 and t["rel"] in ("flat", "compound", "name", "fixed")}
    return " ".join(k[j-1]["kata"] for j in range(min(ids), max(ids)+1))

# Pola 1 (permukaan): "X adalah (sebuah) Y"
P = re.compile(r"^((?:[A-Z][\w.-]*\s?){1,4}) adalah (?:sebuah |seorang |salah satu )?(\w+)")
A = {}
for n, k in enumerate(K):
    m = P.match(" ".join(t["kata"] for t in k))
    if m: A[n] = (m[1].strip(), m[2])
# Pola 2 (sintaksis): subjek dan kopula menempel pada predikat nominal
S = {}
for n, k in enumerate(K):
    for i, t in enumerate(k, 1):
        if t["pos"] in ("NOUN", "PROPN") and any(
                u["induk"] == i and u["rel"] == "cop" for u in k):
            sb = [j for j, u in enumerate(k, 1) if u["induk"] == i
                  and u["rel"] == "nsubj"]
            if sb and k[sb[0]-1]["pos"] == "PROPN":
                S[n] = (frasa(k, sb[0]), t["kata"]); break
print(len(K), "kalimat | pola permukaan:", len(A), "| pola sintaksis:", len(S),
      "| keduanya:", len(A.keys() & S.keys()))
print("Hanya sintaksis:")
for n in [n for n in S if n not in A][:4]:
    print("  ", S[n], "<-", " ".join(t["kata"] for t in K[n])[:80])
print("Berbeda hasil:")
for n in [n for n in A if n in S and A[n][1] != S[n][1]][:3]: print("  ", A[n], S[n])
print("Jenis tersering:", Counter(y.lower() for _, y in S.values()).most_common(8))
