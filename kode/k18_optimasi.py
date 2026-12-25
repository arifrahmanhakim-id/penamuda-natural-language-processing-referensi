import json, numpy as np
from sentence_transformers import CrossEncoder
from rag_sederhana import baca_kalimat, Retriever, Generator, SistemRAG
from evaluasi_rag import evaluasi

# --- Optimasi 1: perluasan kueri dengan glosarium istilah ---
GLOSARIUM = {"chatgpt": "kecerdasan artifisial generatif",
             "menjiplak": "plagiarisme", "nyontek": "plagiarisme",
             "uas": "ujian akhir semester", "cuti": "cuti akademik semester"}
def perluas(kueri):
    tambahan = [v for k, v in GLOSARIUM.items() if k in kueri.lower()]
    return kueri + (" " + " ".join(tambahan) if tambahan else "")

# --- Optimasi 2: pemeringkatan ulang dengan cross-encoder ---
class RetrieverRerank:
    def __init__(self, dasar, n_kandidat=10, perluasan=True):
        self.dasar, self.n, self.perluasan = dasar, n_kandidat, perluasan
        self.ce = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    def cari(self, kueri, k=3):
        q = perluas(kueri) if self.perluasan else kueri
        kandidat = [self.dasar.chunks[i]
                    for i in self.dasar.peringkat_hibrida(q)[:self.n]]
        skor = self.ce.predict([(kueri, c["teks"]) for c in kandidat])
        return [kandidat[i] for i in np.argsort(-skor)[:k]]

# --- Optimasi 3: prompt dengan contoh penolakan (few-shot) ---
PROMPT_BARU = ("Anda adalah asisten akademik. Gunakan HANYA "
               "informasi pada konteks. "
    "Jika konteks tidak memuat jawabannya, jawab persis: "
    "Informasi tidak tersedia dalam dokumen.\n\n"
    "Contoh:\nKonteks: [1] Perpustakaan buka pukul 08.00.\n"
    "Pertanyaan: Berapa harga kopi di kantin?\n"
    "Jawaban: Informasi tidak tersedia dalam dokumen.")

class RetrieverPerluasan:
    def __init__(self, dasar): self.dasar = dasar
    def cari(self, kueri, k=3): return self.dasar.cari(perluas(kueri), k=k)

if __name__ == "__main__":
    chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
    retriever, generator = Retriever(chunks), Generator()

    konfigurasi = {
        "A. Dasar (hibrida, k=3)": SistemRAG(retriever, generator, k=3),
        "B. A + prompt baru": SistemRAG(retriever, generator, k=3,
                                        prompt_sistem=PROMPT_BARU),
        "C. B + perluasan kueri": SistemRAG(RetrieverPerluasan(retriever), generator,
                                            k=3, prompt_sistem=PROMPT_BARU),
        "D. C + rerank (10 -> 3)": SistemRAG(RetrieverRerank(retriever), generator,
                                             k=3, prompt_sistem=PROMPT_BARU),
    }
    semua = {}
    for nama, sistem in konfigurasi.items():
        catatan = []
        skor = evaluasi(sistem, catatan)
        semua[nama] = {"skor": skor, "catatan": catatan}
        print(nama, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in skor.items()}, flush=True)
    json.dump(semua, open("hasil_optimasi.json", "w"), ensure_ascii=False, indent=1)
