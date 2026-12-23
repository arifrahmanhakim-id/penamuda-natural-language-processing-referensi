import numpy as np
from rank_bm25 import BM25Okapi
from rag_sederhana import baca_kalimat, Retriever, tokenisasi
from data_uji import UJI

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
ret = Retriever(chunks)
teks = [c["teks"] for c in chunks]
emas = [next(i for i, t in enumerate(teks) if b.lower() in t.lower())
        for _, b, _ in UJI]
Q = [q for q, _, _ in UJI]

def mrr(f):
    r = [list(np.argsort(-f(q), kind="stable")[:5]) for q in Q]
    return np.mean([1/(x.index(e)+1) if e in x else 0
                    for x, e in zip(r, emas)])

print("BM25: MRR@5 menurut k1 (baris) dan b (kolom)")
print("k1\\b   " + "  ".join(f"{b:.2f}" for b in (0, .25, .5, .75, 1)))
for k1 in (0.5, 1.0, 1.5, 2.0):
    baris = []
    for b in (0, .25, .5, .75, 1):
        m = BM25Okapi([tokenisasi(t) for t in teks], k1=k1, b=b)
        baris.append(mrr(lambda q: m.get_scores(tokenisasi(q))))
    print(f"{k1:<6} " + "  ".join(f"{x:.3f}"[:5] for x in baris))

V = ret.encoder.encode(Q, normalize_embeddings=True)
padat = {q: ret.E @ v for q, v in zip(Q, V)}
leks = {q: ret.bm25.get_scores(tokenisasi(q)) for q in Q}
skala = lambda s: (s - s.min()) / (s.max() - s.min() + 1e-9)
print("\nGabungan berbobot: alpha*padat + (1-alpha)*BM25")
for a in (0, .2, .4, .5, .6, .8, 1):
    print(f"  alpha={a:.1f}  MRR@5="
          f"{mrr(lambda q: a*skala(padat[q]) + (1-a)*skala(leks[q])):.3f}")
print("RRF menurut k (skor seri dibiarkan / dokumen berskor 0 diabaikan):")
def rrf0(q, k):
    s = np.zeros(len(teks))
    for p, d in ((ret.peringkat_bm25(q), leks[q]),
                 (ret.peringkat_dense(q), padat[q] + 9)):
        for r, i in enumerate(p, 1):
            if d[i] > 0: s[i] += 1 / (k + r)
    return s
def mrr_urut(f):
    x = [list(f(q)[:5]) for q in Q]
    return np.mean([1/(a.index(e)+1) if e in a else 0
                    for a, e in zip(x, emas)])
for k in (1, 10, 60, 200):
    print(f"  k={k:<4} MRR@5="
          f"{mrr_urut(lambda q: ret.peringkat_hibrida(q, k)):.3f} / "
          f"{mrr(lambda q: rrf0(q, k)):.3f}")
