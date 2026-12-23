import json, math
from scipy.stats import binomtest

def wilson(k, n, z=1.96):
    p = k / n; t = 1 + z*z/n
    tengah = (p + z*z/(2*n)) / t
    lebar = z / t * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return tengah - lebar, tengah + lebar

print("Selang Wilson 95% untuk proporsi 0,60")
for n in (20, 50, 100, 200, 500, 1000):
    lo, hi = wilson(0.6 * n, n)
    print(f"  n={n:<5} [{lo:.3f}; {hi:.3f}]  lebar={hi-lo:.3f}")

D = json.load(open("hasil_optimasi.json"))
D.update(json.load(open("hasil_generator_besar.json")))
N = {k[0]: [c["benar"] for c in v["catatan"]][:20]
     for k, v in D.items()}
print("\nKetepatan pada 20 pertanyaan")
for k, b in N.items():
    lo, hi = wilson(sum(b), 20)
    print(f"  {k}: {sum(b)/20:.2f}  [{lo:.2f}; {hi:.2f}]")

print("\nMembandingkan pasangan konfigurasi (McNemar eksak)")
for a, b in [("A", "E"), ("D", "F"), ("E", "F")]:
    x = sum(p and not q for p, q in zip(N[a], N[b]))
    y = sum(q and not p for p, q in zip(N[a], N[b]))
    p = binomtest(x, x + y, 0.5).pvalue if x + y else 1
    print(f"  {a} vs {b}: hanya {a}={x}, hanya {b}={y}, p={p:.2f}")

def butuh(p1, p2, za=1.96, zb=0.84):
    """Pertanyaan per kelompok untuk kuasa uji 80%."""
    return math.ceil((za + zb)**2 * (p1*(1-p1) + p2*(1-p2))
                     / (p1 - p2)**2)
print("\nUkuran data uji untuk membedakan:")
for p1, p2 in [(.6, .8), (.6, .7), (.6, .65)]:
    print(f"  {p1:.2f} dan {p2:.2f}: {butuh(p1, p2)} pertanyaan")
