import numpy as np
from sentence_transformers import SentenceTransformer
from rag_sederhana import baca_kalimat, MODEL_EMBEDDING
import faiss                        # diimpor setelah PyTorch
faiss.omp_set_num_threads(1)        # mencegah bentrok OpenMP

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
teks = [f"{c['bagian']}: {c['teks']}" for c in chunks]

encoder = SentenceTransformer(MODEL_EMBEDDING)
E = encoder.encode(teks, normalize_embeddings=True).astype("float32")
print("Matriks embedding:", E.shape, "| memori:", E.nbytes, "bita")

indeks = faiss.IndexFlatIP(E.shape[1])      # inner product = kosinus (vektor ternormalisasi)
indeks.add(E)
faiss.write_index(indeks, "panduan.faiss")  # simpan ke disk
print("Jumlah vektor dalam indeks:", indeks.ntotal)

q = encoder.encode(["Berapa lama waktu sidang?"], normalize_embeddings=True).astype("float32")
skor, idx = indeks.search(q, 3)
for s, i in zip(skor[0], idx[0]):
    print(f"{s:.3f}  [{chunks[i]['bagian']}] {chunks[i]['teks'][:60]}...")
