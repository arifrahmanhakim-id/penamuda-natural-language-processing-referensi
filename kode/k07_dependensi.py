import sys, time, numpy as np
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier
from data_ud import baca_ud

latih, uji = baca_ud("train"), baca_ud("test")

def fitur(k, S, B, anak):
    """Ciri dari dua puncak tumpukan (s1, s2) dan dua kata berikut."""
    f = {}
    def pas(n, i):
        t = k[i-1] if i else dict(kata="<akar>", pos="AKAR")
        f[n+"w"], f[n+"p"] = t["kata"].lower(), t["pos"]; return t["pos"]
    s1 = pas("s1", S[-1]) if S else "-"
    s2 = pas("s2", S[-2]) if len(S) > 1 else "-"
    s3 = pas("s3", S[-3]) if len(S) > 2 else "-"
    b1 = pas("b1", B) if B <= len(k) else "-"
    b2 = pas("b2", B+1) if B < len(k) else "-"
    f["s2s1"], f["s1b1"] = s2 + s1, s1 + b1
    f["s2s1b1"], f["s3s2s1"] = s2 + s1 + b1, s3 + s2 + s1
    f["s1b1b2"] = s1 + b1 + b2
    if len(S) > 1:
        f["w2p1"], f["p2w1"] = f["s2w"] + s1, s2 + f["s1w"]
        f["ww"] = f["s2w"] + "_" + f["s1w"]
        f["jarak"] = str(min(S[-1] - S[-2], 6)) + s2 + s1
    for n, i in (("1", S[-1] if S else 0), ("2", S[-2] if len(S) > 1 else 0)):
        f["anak"+n] = "|".join(sorted(anak[i])[:3])
    return f

def jalan(k, pilih):
    """Arc-standard. pilih(S, B, anak) mengembalikan aksi."""
    S, B, n, anak = [0], 1, len(k), [[] for _ in range(len(k)+1)]
    H, R = [0]*(n+1), ["root"]*(n+1)
    while B <= n or len(S) > 1:
        a = pilih(S, B, anak)
        if a == "GESER": S.append(B); B += 1; continue
        arah, rel = a.split("-")
        i, h = (S.pop(-2), S[-1]) if arah == "KIRI" else (S.pop(), S[-1])
        H[i], R[i] = h, rel; anak[h].append(rel)
    return H, R

def oracle(k, S, B, anak):
    if len(S) > 1:
        s1, s2 = S[-1], S[-2]
        if s2 and k[s2-1]["induk"] == s1: return "KIRI-" + k[s2-1]["rel"]
        if k[s1-1]["induk"] == s2 and not any(
                t["induk"] == s1 for t in k[B-1:]):
            return "KANAN-" + k[s1-1]["rel"]
    return "GESER" if B <= len(k) else None

def proyektif(k):
    b = [(min(i, t["induk"]), max(i, t["induk"])) for i, t in enumerate(k, 1)]
    return not any(a < c < d < e for a, d in b for c, e in b)

P = [k for k in latih if proyektif(k)]
print(f"{len(latih)} kalimat latih ({len(P)/len(latih):.1%} proyektif), {len(uji)} uji")
F, Y = [], []
for k in P:
    def catat(S, B, anak):
        a = oracle(k, S, B, anak); F.append(fitur(k, S, B, anak)); Y.append(a)
        return a
    jalan(k, catat)
t0 = time.time(); v = DictVectorizer(); X = v.fit_transform(F)
m = SGDClassifier(loss="log_loss", alpha=3e-6, max_iter=8, tol=None,
                  random_state=0).fit(X, Y)
print(f"{X.shape[0]:,} keadaan, {X.shape[1]:,} ciri, {len(m.classes_)} aksi, "
      f"{time.time()-t0:.0f} dtk")

W, V = m.coef_.T.copy(order="C"), v.vocabulary_        # baris = ciri, cepat dijumlahkan
def tebak(k):
    def pilih(S, B, anak):
        f = fitur(k, S, B, anak).items()
        ids = [V[c] for c in (f"{n}={x}" for n, x in f) if c in V]
        d = W[ids].sum(0) + m.intercept_
        for i in np.argsort(-d):
            a = m.classes_[i]
            if a == "GESER" and B <= len(k): return a
            if a[:4] == "KIRI" and len(S) > 2: return a
            if a[:5] == "KANAN" and (len(S) > 2 or len(S) == 2 and B > len(k)):
                return a
    return jalan(k, pilih)

def skor(nama, fungsi):
    u = l = n = 0; per = Counter(); ada = Counter()
    for k in uji:
        H, R = fungsi(k)
        for i, t in enumerate(k, 1):
            if t["pos"] == "PUNCT": continue
            n += 1; kena = H[i] == t["induk"]; u += kena
            l += kena and R[i] == t["rel"]
            j = min(abs(i - t["induk"]), 7) if t["induk"] else 0
            ada[j] += 1; per[j] += kena
    print(f"{nama:<18} UAS={u/n:.3f}  LAS={l/n:.3f}")
    return {j: round(per[j]/ada[j], 3) for j in sorted(ada)}

if __name__ == "__main__":
    skor("Induk = kata kiri", lambda k: ([0]+list(range(len(k))), ["nmod"]*(len(k)+1)))
    print("UAS menurut jarak:", skor("Arc-standard", tebak))
    kal = [dict(kata=w, pos=p) for w, p in [("Saya", "PRON"), ("membeli", "VERB"),
           ("buku", "NOUN"), ("di", "ADP"), ("toko", "NOUN"), ("itu", "DET")]]
    H, R = tebak(kal)
    for i, t in enumerate(kal, 1):
        print(f"  {t['kata']:<8} <-{R[i]}- {(kal[H[i]-1]['kata'] if H[i] else 'AKAR')}")
