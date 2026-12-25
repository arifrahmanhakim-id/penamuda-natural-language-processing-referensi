import json
from rag_sederhana import baca_kalimat, Retriever, Generator, SistemRAG
from evaluasi_rag import evaluasi
from k18_optimasi import RetrieverRerank, PROMPT_BARU

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
retriever = Retriever(chunks)
besar = Generator("Qwen/Qwen2.5-1.5B-Instruct")
konfigurasi = {
    "E. A dengan generator 1.5B": SistemRAG(retriever, besar, k=3),
    "F. D dengan generator 1.5B": SistemRAG(RetrieverRerank(retriever), besar, k=3,
                                            prompt_sistem=PROMPT_BARU),
}
semua = {}
for nama, sistem in konfigurasi.items():
    catatan = []
    skor = evaluasi(sistem, catatan)
    semua[nama] = {"skor": skor, "catatan": catatan}
    print(nama, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in skor.items()}, flush=True)
json.dump(semua, open("hasil_generator_besar.json", "w"), ensure_ascii=False, indent=1)
