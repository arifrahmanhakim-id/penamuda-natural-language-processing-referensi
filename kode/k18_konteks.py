import numpy as np, time
from rag_sederhana import (baca_kalimat, Retriever, Generator, SistemRAG)
from data_uji import UJI, TAK_TERJAWAB, PENOLAKAN, benar

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
ret, gen = Retriever(chunks), Generator()
teks = [c["teks"] for c in chunks]

class Tetap:                      # pencari yang selalu benar (orakel)
    def __init__(self, n_pengecoh): self.n = n_pengecoh
    def cari(self, q, k=3):
        b = next(b for t, b, _ in UJI if t == q)
        emas = [c for c in chunks if b.lower() in c["teks"].lower()][:1]
        lain = [c for c in ret.cari(q, k=self.n + 1) if c not in emas]
        return emas + lain[:self.n]

def uji(nama, pencari, k):
    s = SistemRAG(pencari, gen, k=k); t0 = time.time(); tepat = hit = 0
    for q, b, f in UJI:
        j, kon = s.tanya(q); tepat += benar(j, f)
        hit += any(b.lower() in c["teks"].lower() for c in kon)
    t = (time.time() - t0) / len(UJI)
    n = np.mean([len(gen.tok(s.susun_prompt(q, s.retriever.cari(q, k=k))
                 [1]["content"]).input_ids) for q, _, _ in UJI])
    print(f"{nama:<20} Hit={hit/20:.2f} tepat={tepat/20:.2f} "
          f"token={n:.0f} waktu={t:.1f} dtk", flush=True)

for k in (1, 3, 5, 10): uji(f"Hibrida k={k}", ret, k)
uji("Orakel, 0 pengecoh", Tetap(0), 1)
uji("Orakel, 2 pengecoh", Tetap(2), 3)
uji("Orakel, 4 pengecoh", Tetap(4), 5)
