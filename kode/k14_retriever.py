from rag_sederhana import baca_kalimat, Retriever
from data_uji import UJI

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
ret = Retriever(chunks)
print("Jumlah chunk:", len(chunks))

kueri = "Bolehkah memakai ChatGPT untuk menulis skripsi?"
for metode in ["bm25", "dense", "hibrida"]:
    print(f"\n[{metode}] {kueri}")
    for r, c in enumerate(ret.cari(kueri, k=3, metode=metode), start=1):
        print(f"  {r}. {c['teks'][:72]}...")

# Evaluasi pada 20 pertanyaan uji
print(f"\n{'Metode':<9} Hit@1  Hit@3  MRR@5")
for metode in ["bm25", "dense", "hibrida"]:
    hit1 = hit3 = mrr = 0
    for tanya, bukti, _ in UJI:
        hasil = [c["teks"] for c in ret.cari(tanya, k=5, metode=metode)]
        posisi = [r for r, t in enumerate(hasil, start=1)
                  if bukti.lower() in t.lower()]
        if posisi:
            hit1 += posisi[0] == 1; hit3 += posisi[0] <= 3; mrr += 1 / posisi[0]
    n = len(UJI)
    print(f"{metode:<9} {hit1/n:.2f}   {hit3/n:.2f}   {mrr/n:.3f}")
