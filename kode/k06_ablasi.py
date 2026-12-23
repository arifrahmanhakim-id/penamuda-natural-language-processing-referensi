import sklearn_crfsuite
from k06_crf import D, fitur, entitas, nilai

BUANG = {"Lengkap": (), "Tanpa kata": ("kata",),
         "Tanpa awalan/akhiran": ("awalan", "akhiran"),
         "Tanpa kapital": ("kapital", "semua_kapital"),
         "Tanpa kata tetangga": ("-2:", "-1:", "1:", "2:")}
y = {b: [[t for _, t in k] for k in K] for b, K in D.items()}

def fit(buang):
    ok = lambda n: not any(n == b or n.endswith(":" + b) or
                           (b.endswith(":") and n.startswith(b)) for b in buang)
    X = lambda K: [[{n: v for n, v in fitur(k, i).items() if ok(n)}
                    for i in range(len(k))] for k in K]
    m = sklearn_crfsuite.CRF(c1=0.1, c2=0.1, max_iterations=100)
    return m.fit(X(D["train"]), y["train"]).predict(X(D["test"]))

for nama, b in BUANG.items():
    P = fit(b); p, r, f = nilai(y["test"], P)["MIKRO"]
    print(f"{nama:<22} P={p:.3f} R={r:.3f} F1={f:.3f}")
    if not b: lengkap = P

teks = lambda k, e: " ".join(w for w, _ in k[e[1]:e[2]]).lower()
dikenal = {teks(k, e) for k, t in zip(D["train"], y["train"]) for e in entitas(t)}
for nama, syarat in [("Pernah dilihat", True), ("Belum pernah dilihat", False)]:
    n = kena = 0
    for k, t, q in zip(D["test"], y["test"], lengkap):
        T = entitas(q)
        for e in entitas(t):
            if (teks(k, e) in dikenal) == syarat: n += 1; kena += e in T
    print(f"{nama:<22} n={n}  recall={kena/n:.3f}")

# jenis galat: batas salah, jenis salah, terlewat, berlebih
G = dict(batas=0, jenis=0, terlewat=0, berlebih=0)
for t, q in zip(y["test"], lengkap):
    A, T = entitas(t), entitas(q); pakai = set()
    for e in A - T:
        mirip = [g for g in T - A if g[1] < e[2] and e[1] < g[2]]
        if not mirip: G["terlewat"] += 1; continue
        pakai.update(mirip)
        G["jenis" if any(g[1:] == e[1:] for g in mirip) else "batas"] += 1
    G["berlebih"] += len(T - A - pakai)
print(G)
