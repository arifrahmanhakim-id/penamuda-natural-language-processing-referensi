"""Bab 1: kata berkelas ganda, panjang dan kekerapan kata, sanding kata, serta anotator yang berbeda pendapat."""
import re, math, numpy as np
from collections import Counter, defaultdict
from data_ud import baca_ud
from data_smsa import latih
U = baca_ud("train"); T = [(t["kata"].lower(), t["pos"]) for k in U for t in k if t["kata"].isalpha()]
print("[1] Kelas kata ganda"); K = defaultdict(Counter)
for w, p in T: K[w][p] += 1
g = {w for w in K if len(K[w]) > 1}; print(f"jenis kata={len(K)} berkelas ganda={len(g)/len(K):.1%} dari kemunculan={sum(w in g for w, _ in T)/len(T):.1%}")
for w in sorted(g, key=lambda w: -sum(K[w].values()) * (1 - max(K[w].values()) / sum(K[w].values())))[:6]: print(f"  {w:<8}", dict(K[w].most_common(3)))
print("[2] Panjang kata menurut peringkat"); R = [re.findall(r"[a-z]+", t.lower()) for t in latih.teks]; F = Counter(w for k in R for w in k); u = [w for w, _ in F.most_common()]
for a, b in ((0, 100), (100, 1000), (1000, 5000), (5000, len(u))): print(f"peringkat {a+1:>5}-{b:<6} rata-rata={np.mean([len(w) for w in u[a:b]]):.2f} huruf, bagian kemunculan={sum(F[w] for w in u[a:b])/sum(F.values()):.1%}")
print("[3] Sanding kata (PMI, sekurangnya 30 kali)"); B = Counter(p for k in R for p in zip(k, k[1:])); n = sum(F.values()); m = sum(B.values())
pmi = {p: math.log2(c / m / (F[p[0]] / n * F[p[1]] / n)) for p, c in B.items() if c >= 30}
for p in sorted(pmi, key=pmi.get, reverse=True)[:8]: print(f"  {' '.join(p):<22} f={B[p]:>4} PMI={pmi[p]:.2f}")
print("  tersering:", [(" ".join(p), c, round(pmi[p], 2)) for p, c in B.most_common(5)])
print("[4] Imbuhan"); d = Counter()
for w in T:
    x = w[0]; a = next((q for q in ("meng", "meny", "mem", "men", "me", "ber", "ter", "peng", "pem", "pen", "per", "pe", "di", "ke", "se") if x.startswith(q) and len(x) > len(q) + 3), ""); d[a] += w[1] == "VERB"
v = sum(d.values()); print(f"verba={v} tanpa awalan={d['']/v:.1%}", [(a, f"{c/v:.1%}") for a, c in d.most_common(7) if a])
print("[5] Menggabungkan suara anotator"); r = np.random.default_rng(0); N = 20000
for q in (.6, .7, .8, .9): print(f"ketepatan seorang={q}:", [f"{k} orang={np.mean((r.random((N, k)) < q).sum(1) > k/2):.3f}" for k in (1, 3, 5, 9)])
