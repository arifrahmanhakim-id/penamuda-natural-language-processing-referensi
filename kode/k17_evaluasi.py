"""Bab 17 - Evaluasi sistem RAG dasar + contoh F1 token (kunci latihan C2)."""
from rag_sederhana import baca_kalimat, Retriever, Generator, SistemRAG
from evaluasi_rag import evaluasi

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
sistem = SistemRAG(Retriever(chunks), Generator(), k=3)
print(evaluasi(sistem))

# --- F1 token (latihan C2) ---
import re
def f1_token(jawaban, acuan):
    j, a = re.findall(r"\w+", jawaban.lower()), re.findall(r"\w+", acuan.lower())
    sama = len(set(j) & set(a))
    if sama == 0:
        return 0.0
    p, r = sama / len(set(j)), sama / len(set(a))
    return 2 * p * r / (p + r)
print("F1 token contoh:", round(f1_token("masa studi paling lama 7 tahun",
                                          "paling lama tujuh tahun akademik"), 3))
