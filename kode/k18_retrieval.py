import numpy as np
from sentence_transformers import CrossEncoder
from rag_sederhana import baca_kalimat, Retriever
from k18_optimasi import perluas
from data_uji import UJI

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
ret = Retriever(chunks)
ce = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

def hibrida(q):
    return list(ret.peringkat_hibrida(q))

def rerank(q, n=10, kueri_asli=None):
    kandidat = hibrida(q)[:n]
    skor = ce.predict([(kueri_asli or q, chunks[i]["teks"]) for i in kandidat])
    return [kandidat[i] for i in np.argsort(-skor)]

def nilai(fungsi, k=5):
    mrr = hit1 = 0
    for tanya, bukti, _ in UJI:
        top = fungsi(tanya)[:k]
        pos = [r for r, i in enumerate(top, 1) if bukti.lower() in chunks[i]["teks"].lower()]
        if pos:
            mrr += 1 / pos[0]; hit1 += pos[0] == 1
    return hit1 / len(UJI), mrr / len(UJI)

print("Recall@k hibrida:", {k: sum(any(b.lower() in chunks[i]["teks"].lower()
      for i in hibrida(t)[:k]) for t, b, _ in UJI) / len(UJI) for k in (1, 3, 5, 10)})
varian = {"Hibrida (dasar)":              hibrida,
          "+ perluasan kueri":            lambda q: hibrida(perluas(q)),
          "+ rerank (10 kandidat)":       rerank,
          "+ perluasan + rerank":         lambda q: rerank(perluas(q), kueri_asli=q)}
for nama, f in varian.items():
    h1, m = nilai(f)
    print(f"{nama:<26} Hit@1={h1:.2f}  MRR@5={m:.3f}")

for q in ["Bolehkah memakai ChatGPT untuk menulis skripsi?", "Berapa kali maksimal boleh cuti?"]:
    target = "generatif" if "ChatGPT" in q else "paling banyak dua semester"
    gi = next(i for i, c in enumerate(chunks) if target in c["teks"])
    print(f"\n{q}\n  peringkat asli: {hibrida(q).index(gi) + 1}"
          f" | setelah perluasan: {hibrida(perluas(q)).index(gi) + 1}"
          f" | kueri diperluas: '{perluas(q)}'")
