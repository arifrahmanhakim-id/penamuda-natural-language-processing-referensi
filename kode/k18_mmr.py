import numpy as np
from rag_sederhana import baca_kalimat, Retriever

def mmr(q, E, k, lam):
    rel = E @ q; pilih, sisa = [], list(range(len(E)))
    while len(pilih) < k:
        ulang = (E[sisa] @ E[pilih].T).max(1) if pilih else 0
        i = sisa[int(np.argmax(lam * rel[sisa] - (1 - lam) * ulang))]
        pilih.append(i); sisa.remove(i)
    return pilih

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
r = Retriever(chunks)
q = r.encoder.encode(["Apa saja sanksi dan larangan etika akademik?"],
                     normalize_embeddings=True)[0]
for lam in (1.0, 0.8, 0.5):
    p = mmr(q, r.E, 4, lam); S = r.E[p] @ r.E[p].T
    print(f"lambda={lam}: kemiripan antarhasil="
          f"{S[np.triu_indices(4, 1)].mean():.3f}")
    for i in p: print(f"   {r.E[i] @ q:.2f} {chunks[i]['teks'][:62]}...")
