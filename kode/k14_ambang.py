import numpy as np
from sklearn.metrics import roc_auc_score
from rag_sederhana import baca_kalimat, Retriever
from data_uji import UJI, TAK_TERJAWAB

LUAR = TAK_TERJAWAB + ["Apakah kampus menyediakan asrama?",
 "Siapa dekan fakultas teknik?", "Berapa kuota penerima beasiswa tahun ini?",
 "Di mana letak kantin kampus?", "Bagaimana cara mengganti kata sandi portal?",
 "Apakah ada jurusan kedokteran?", "Berapa tarif parkir mahasiswa?",
 "Kapan jadwal vaksinasi di kampus?", "Bagaimana cara mendaftar unit kegiatan mahasiswa?",
 "Berapa jumlah dosen tetap universitas ini?", "Apa akreditasi program studi hukum?",
 "Berapa biaya legalisir ijazah?", "Resep rendang yang enak apa?",
 "Siapa presiden pertama Indonesia?", "Berapa harga tiket kereta ke Surabaya?",
 "Bagaimana cuaca besok?", "Apa ibu kota Australia?"]
r = Retriever(baca_kalimat("../data/panduan_akademik_fiktif.txt"))

def skor(q):
    from rag_sederhana import tokenisasi
    return (float((r.encoder.encode([q], normalize_embeddings=True) @ r.E.T).max()),
            float(r.bm25.get_scores(tokenisasi(q)).max()))
A = np.array([skor(q) for q, *_ in UJI]); B = np.array([skor(q) for q in LUAR])
y = np.r_[np.ones(len(A)), np.zeros(len(B))]
print(len(A), "terjawab,", len(B), "di luar dokumen")
for j, nama in enumerate(("Kosinus", "BM25")):
    s = np.r_[A[:, j], B[:, j]]
    print(f"{nama}: rerata terjawab={A[:, j].mean():.3f} luar={B[:, j].mean():.3f} "
          f"AUC={roc_auc_score(y, s):.3f}")
for t in (0.4, 0.5, 0.6, 0.7):
    print(f"ambang {t}: terjawab lolos={np.mean(A[:, 0] >= t):.2f} "
          f"luar tertahan={np.mean(B[:, 0] < t):.2f}")
i = np.argsort(-B[:, 0])[:3]; print([(LUAR[k], round(B[k, 0], 2)) for k in i])
