import sklearn_crfsuite
from collections import Counter
from data_label import baca_kalimat

D = {b: baca_kalimat(f"../data/nergrit_{b}.txt")
     for b in ("train", "valid", "test")}

def fitur(kal, i, konteks=True):
    w = kal[i][0]
    f = {"kata": w.lower(), "akhiran": w[-3:].lower(),
         "awalan": w[:3].lower(), "kapital": w.istitle(),
         "semua_kapital": w.isupper(), "angka": w.isdigit(),
         "awal": i == 0}
    if konteks:
        for g in (-2, -1, 1, 2):
            if 0 <= i + g < len(kal):
                v = kal[i + g][0]
                f[f"{g}:kata"] = v.lower()
                f[f"{g}:kapital"] = v.istitle()
    return f

def entitas(tag):
    """Ubah barisan BIO menjadi himpunan (jenis, awal, akhir)."""
    hasil, mulai, jenis = set(), None, None
    for i, t in enumerate(list(tag) + ["O"]):
        if mulai is not None and t != "I-" + jenis:
            hasil.add((jenis, mulai, i)); mulai = None
        if t[0] == "B" or (t[0] == "I" and mulai is None):
            mulai, jenis = i, t[2:]
    return hasil

def nilai(acuan, tebakan):
    tp, fp, fn = Counter(), Counter(), Counter()
    for a, t in zip(acuan, tebakan):
        A, T = entitas(a), entitas(t)
        for e in A & T: tp[e[0]] += 1
        for e in T - A: fp[e[0]] += 1
        for e in A - T: fn[e[0]] += 1
    hasil = {}
    for j in sorted(tp + fn) + ["MIKRO"]:
        x, y, z = [(sum(c.values()) if j == "MIKRO" else c[j])
                   for c in (tp, fp, fn)]
        p, r = x / (x + y), x / (x + z)
        hasil[j] = (p, r, 2 * p * r / (p + r))
    return hasil

if __name__ == "__main__":
    y = lambda K: [[t for _, t in k] for k in K]
    print({b: (len(K), sum(len(entitas(a)) for a in y(K)))
           for b, K in D.items()})
    for nama, kon in [("Tanpa konteks", False), ("Dengan konteks", True)]:
        X = lambda K: [[fitur(k, i, kon) for i in range(len(k))]
                       for k in K]
        crf = sklearn_crfsuite.CRF(c1=0.1, c2=0.1, max_iterations=100)
        crf.fit(X(D["train"]), y(D["train"]))
        P = crf.predict(X(D["test"]))
        n = sum(len(k) for k in P)
        ak = sum(a == b for p, k in zip(P, y(D["test"]))
                 for a, b in zip(p, k)) / n
        print(f"\n{nama}: akurasi token = {ak:.3f}")
        for j, (p, r, f) in nilai(y(D["test"]), P).items():
            print(f"  {j:<13} P={p:.3f} R={r:.3f} F1={f:.3f}")
    print("\nTransisi terkuat:", [(a, b, round(w, 1)) for (a, b), w in
          Counter(crf.transition_features_).most_common(4)])
    print("Transisi terlemah:", [(a, b, round(w, 1)) for (a, b), w in
          Counter(crf.transition_features_).most_common()[-3:]])
    kal = [(w,) for w in ("Presiden Joko Widodo meresmikan jalan tol "
                          "di Kota Semarang .").split()]
    print(crf.predict_single([fitur(kal, i) for i in range(len(kal))]))
