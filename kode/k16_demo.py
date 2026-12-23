from rag_sederhana import baca_kalimat, Retriever, Generator, SistemRAG

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
rag = SistemRAG(Retriever(chunks), Generator(), k=3)

for tanya in ["Berapa SKS minimal untuk mengambil skripsi?",
              "Berapa batas maksimal kemiripan naskah skripsi?",
              "Bolehkah memakai ChatGPT untuk menulis skripsi?",
              "Berapa biaya UKT per semester?"]:
    jawaban, konteks = rag.tanya(tanya)
    print(f"T: {tanya}\nJ: {jawaban}")
    for c in konteks:
        print(f"   - [{c['bagian']}] {c['teks'][:64]}...")
    print()
