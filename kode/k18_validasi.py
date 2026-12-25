import numpy as np
from rag_sederhana import baca_kalimat, Retriever, tokenisasi
from data_uji import UJI

r = Retriever(baca_kalimat("../data/panduan_akademik_fiktif.txt"))
teks = [c["teks"].lower() for c in r.chunks]
A = np.linspace(0, 1, 11); R = np.zeros((len(UJI), len(A)))
for i, (q, bukti, _) in enumerate(UJI):
    d = r.E @ r.encoder.encode([q], normalize_embeddings=True)[0]
    b = r.bm25.get_scores(tokenisasi(q))
    n = lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
    g = [bukti.lower() in t for t in teks]
    for j, a in enumerate(A):
        s = a * n(d) + (1 - a) * n(b); k = np.argsort(-s)[:5]
        R[i, j] = next((1/(p+1) for p, x in enumerate(k) if g[x]), 0)
print("MRR@5 per alfa:", R.mean(0).round(3))
j = R.mean(0).argmax()
print(f"dipilih pada seluruh data: alfa={A[j]:.1f}, MRR={R.mean(0)[j]:.3f}")
pil, luar = [], []
for i in range(len(R)):                         # tinggalkan satu pertanyaan
    s = np.delete(R, i, 0).mean(0).argmax(); pil.append(A[s]); luar.append(R[i, s])
print(f"tinggalkan-satu: MRR={np.mean(luar):.3f}, "
      f"alfa terpilih={sorted(set(np.round(pil, 1).tolist()))}")
acak = np.random.default_rng(0); dl, lr = [], []
for _ in range(2000):                           # belah dua acak
    p = acak.permutation(len(R)); a, b = p[:10], p[10:]
    s = R[a].mean(0).argmax(); dl.append(R[a, s].mean()); lr.append(R[b, s].mean())
print(f"belah dua: data penyetelan={np.mean(dl):.3f}, "
      f"data simpanan={np.mean(lr):.3f}, "
      f"optimisme={np.mean(dl)-np.mean(lr):.3f}")
