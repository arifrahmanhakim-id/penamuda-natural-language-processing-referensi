"""Bab 2: memotong kalimat, koreksi ejaan dengan kanal bising, tanda baca, dan kata tak dikenal."""
import re, random, math
from collections import Counter
from data_smsa import latih, uji
print("[1] Memotong kalimat")
S = {"dr", "prof", "jl", "no", "hal", "ir", "drs", "pt", "tbk", "dsb", "dll", "yth", "rp"}
def naif(t): return [x for x in re.split(r"(?<=[.!?])\s+", t) if x]
def aturan(t):
    h, a = [], 0
    for m in re.finditer(r"[.!?]+[\"”)]*\s+(?=[\"“(]?[A-Z0-9])", t):
        w = re.findall(r"[\w]+(?=[.!?]+[\"”)]*\s*$)", t[a:m.end()]); w = w[-1].lower() if w else ""
        if t[m.start()] == "." and (w in S or len(w) == 1): continue
        h.append(t[a:m.end()].strip()); a = m.end()
    return h + [t[a:].strip()] if t[a:].strip() else h
t = "Prof. Dr. Siti tinggal di Jl. Melati No. 5. Harganya Rp 1.500.000 per bulan. Mahal? Tidak juga! PT Maju Tbk. membuka cabang di Bandung."
for n, f in (("naif", naif), ("aturan", aturan)): print(n, len(f(t)), f(t))
print("[2] Kanal bising")
F = Counter(re.findall(r"[a-z]+", " ".join(latih.teks).lower())); V = {w: c for w, c in F.items() if c >= 5 and len(w) > 2}; n = sum(V.values()); A = "abcdefghijklmnopqrstuvwxyz"
def dekat(w):
    p = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return {a + b[1:] for a, b in p if b} | {a + b[1] + b[0] + b[2:] for a, b in p if len(b) > 1} | {a + c + b[1:] for a, b in p if b for c in A} | {a + c + b for a, b in p for c in A}
def calon(w): return [w] if w in V else [x for x in dekat(w) if x in V] or [x for y in dekat(w) for x in dekat(y) if x in V] or [w]
D = [re.findall(r"[a-z]+", t.lower()) for t in latih.teks]; B = Counter(p for k in D for p in zip(k, k[1:]))
r = random.Random(0); uk = [re.findall(r"[a-z]+", t.lower()) for t in uji.teks]
kasus = []
while len(kasus) < 1500:
    k = r.choice(uk)
    if len(k) < 3: continue
    i = r.randrange(1, len(k) - 1); w = k[i]
    if w in V and len(w) > 3: s = r.choice(sorted(dekat(w) - {w})); kasus.append((k[i-1], w, s, k[i+1]))
P = lambda a, w: math.log((B[a, w] + .1 * V.get(w, 0) / n * 100) / (F[a] + 10) + 1e-12)
acak = lambda a, s, b: r.choice(sorted(calon(s)))
satu = lambda a, s, b: max(calon(s), key=lambda x: V.get(x, 0))
dua = lambda a, s, b: max(calon(s), key=lambda x: P(a, x) + P(x, b))
print("salah ketik yang kebetulan kata lain:", f"{sum(s in V for _, _, s, _ in kasus)/1500:.1%}")
for nm, f in (("acak", acak), ("kekerapan", satu), ("kekerapan dan tetangga", dua)): print(f"{nm:<24} benar={sum(f(a, s, b) == w for a, w, s, b in kasus)/1500:.3f}")
for a, w, s, b in kasus[:400]:
    if satu(a, s, b) != w == dua(a, s, b): print("  ", a, f"[{s}]", b, "->", satu(a, s, b), "|", dua(a, s, b)); break
print("[3] Kata tak dikenal menurut jumlah data")
for m in (500, 1000, 2000, 5000, 11000):
    K = {w for k in D[:m] for w in k}; x = [w for k in uk for w in k]; print(f"n={m:<6} kosakata={len(K):>6} kemunculan tak dikenal={sum(w not in K for w in x)/len(x):.1%} jenis tak dikenal={len(set(x)-K)/len(set(x)):.1%}")
