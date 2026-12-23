import re, numpy as np
from sentence_transformers import SentenceTransformer
from rag_sederhana import MODEL_EMBEDDING

m = SentenceTransformer(MODEL_EMBEDDING)
isi = open("../data/panduan_akademik_fiktif.txt", encoding="utf-8").read()
kal, bab = [], []
for b in isi.splitlines():
    if b.startswith("BAB"): kini = b
    elif b.strip() and not b.startswith("PANDUAN"):
        kal.append(b.strip()); bab.append(kini)
E = m.encode(kal, normalize_embeddings=True)
sim = (E[:-1] * E[1:]).sum(1)
asli = {i for i in range(len(kal)-1) if bab[i] != bab[i+1]}
print("Kemiripan rata-rata, dalam bab :",
      round(float(np.mean([s for i, s in enumerate(sim)
                           if i not in asli])), 3))
print("Kemiripan rata-rata, batas bab :",
      round(float(np.mean([sim[i] for i in asli])), 3))
for p in (15, 25, 40):
    t = np.percentile(sim, p); tebak = set(np.where(sim < t)[0])
    k = len(tebak & asli)
    print(f"persentil {p}: ambang={t:.3f} potongan={len(tebak)+1} "
          f"presisi={k/len(tebak):.2f} recall={k/len(asli):.2f}")
