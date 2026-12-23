import re, numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from rag_sederhana import tokenisasi, MODEL_EMBEDDING
from k15_chunking import chunk_karakter, chunk_kalimat
from data_uji import UJI

teks = open("../data/panduan_akademik_fiktif.txt", encoding="utf-8").read()
print("Panjang setelah spasi dinormalkan:", len(re.sub(r"\s+", " ", teks).strip()))
encoder = SentenceTransformer(MODEL_EMBEDDING)

def mrr_hibrida(chunks, k=5):
    bm = BM25Okapi([tokenisasi(c) for c in chunks])
    E = encoder.encode(chunks, normalize_embeddings=True)
    total = hit3 = 0
    for tanya, bukti, _ in UJI:
        skor = np.zeros(len(chunks))
        q = encoder.encode([tanya], normalize_embeddings=True)[0]
        for p in (np.argsort(-bm.get_scores(tokenisasi(tanya))), np.argsort(-(E @ q))):
            for r, i in enumerate(p, start=1):
                skor[i] += 1 / (60 + r)
        top = np.argsort(-skor)[:k]
        pos = [r for r, i in enumerate(top, 1) if bukti.lower() in chunks[i].lower()]
        if pos:
            total += 1 / pos[0]; hit3 += pos[0] <= 3
    return total / len(UJI), hit3 / len(UJI)

print(f"{'Strategi':<24}{'n_chunk':>8}{'rata2 kar':>10}{'MRR@5':>8}{'Hit@3':>7}")
varian = [("Karakter 150/0", chunk_karakter(teks, 150, 0)),
          ("Karakter 150/30", chunk_karakter(teks, 150, 30)),
          ("Karakter 300/0", chunk_karakter(teks, 300, 0)),
          ("Karakter 300/50", chunk_karakter(teks, 300, 50)),
          ("Karakter 600/100", chunk_karakter(teks, 600, 100)),
          ("Kalimat utuh <=300", chunk_kalimat(teks, 300)),
          ("Per kalimat", [l.strip() for l in teks.splitlines()
                           if l.strip() and not l.startswith(("BAB", "PANDUAN"))])]
for nama, ch in varian:
    m, h = mrr_hibrida(ch)
    print(f"{nama:<24}{len(ch):>8}{np.mean([len(c) for c in ch]):>10.0f}{m:>8.3f}{h:>7.2f}")
