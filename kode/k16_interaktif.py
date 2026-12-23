"""Bab 16 - Antarmuka baris perintah untuk sistem RAG (ketik pertanyaan, Enter kosong untuk keluar)."""
from rag_sederhana import baca_kalimat, Retriever, Generator, SistemRAG

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
rag = SistemRAG(Retriever(chunks), Generator(), k=3)
while True:
    tanya = input("\nPertanyaan (kosongkan untuk keluar): ").strip()
    if not tanya:
        break
    jawaban, konteks = rag.tanya(tanya)
    print("Jawaban:", jawaban)
    print("Sumber :", "; ".join(sorted({c["bagian"] for c in konteks})))
