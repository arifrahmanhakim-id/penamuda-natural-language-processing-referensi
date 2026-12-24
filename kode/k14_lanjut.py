"""Bab 14: pengecoh yang bertambah, pertanyaan yang diparafrase, konstanta RRF, dan peleburan skor."""
import numpy as np
from rank_bm25 import BM25Okapi
from data_uji import UJI
from data_ud import baca_ud
from rag_sederhana import Retriever, baca_kalimat, tokenisasi
C = baca_kalimat("../data/panduan_akademik_fiktif.txt"); R = Retriever(C); n0 = len(C)
Lain = [" ".join(t["kata"] for t in k) for k in baca_ud("train") if 6 <= len(k) <= 40][:3200]; EL = R.encoder.encode(Lain, normalize_embeddings=True, batch_size=64)
ganti = ["Jumlah kredit terkecil supaya boleh mulai menulis tugas akhir?", "Indeks prestasi terendah untuk memulai tugas akhir?", "Ujian tugas akhir berlangsung berapa menit?", "Seberapa besar tingkat kesamaan tulisan yang masih ditoleransi?",
 "Bulan apa kuliah paruh kedua tahun ajaran dibuka?", "Kalau nilai rata-rata semester lalu 3,2, beban kuliahnya boleh berapa?", "Seberapa sering harus masuk kelas supaya bisa ujian akhir?", "Bagaimana memperoleh predikat pujian saat lulus?",
 "Sampai kapan seseorang boleh berkuliah S1?", "Kalau berhenti sementara, masih ditagih uang kuliah?", "Berapa semester boleh berhenti sementara?", "Total kredit untuk menamatkan S1?", "Tenggat protes hasil ujian?", "Huruf B dikonversi menjadi angka berapa?",
 "Seberapa sering harus bertemu pembimbing?", "Tenggat mengumpulkan perbaikan tulisan sesudah ujian akhir?", "Bagaimana aturan memakai AI untuk karya tulis?", "Akibat menyalin pekerjaan orang lain?", "Upacara kelulusan berlangsung bulan apa?", "Ujian akhir dihadiri berapa dosen penilai?"]
def ukur(S, teks): 
    r = np.array([min(int((s > s[i]).sum()) + 1 for i in range(n0) if b.lower() in teks[i].lower()) for s, (_, b, _) in zip(S, UJI)]); return f"Hit@1={np.mean(r==1):.2f} Hit@3={np.mean(r<=3):.2f} MRR={np.mean(1/r):.3f}"
def skor(Q, m):
    teks = [c["teks"] for c in C] + Lain[:m]; b = BM25Okapi([tokenisasi(t) for t in teks]); E = np.vstack([R.E, EL[:m]])
    return teks, np.array([b.get_scores(tokenisasi(q)) for q in Q]), R.encoder.encode(Q, normalize_embeddings=True) @ E.T
pr = lambda S: np.argsort(np.argsort(-S, axis=1, kind="stable"), axis=1) + 1
rrf = lambda A, B, k=60: 1 / (k + pr(A)) + 1 / (k + pr(B))
nr = lambda S: (S - S.min(1, keepdims=True)) / (S.max(1, keepdims=True) - S.min(1, keepdims=True) + 1e-9)
asli = [q for q, _, _ in UJI]
print("[1] Pengecoh")
for m in (0, 200, 800, 3200):
    t, B, D = skor(asli, m)
    for nm, S in (("BM25", B), ("padat", D), ("RRF", rrf(B, D))): print(f"pengecoh={m:<5}{nm:<6}{ukur(S, t)}")
print("[2] Pertanyaan diparafrase"); t, B, D = skor(ganti, 0)
for nm, S in (("BM25", B), ("padat", D), ("RRF", rrf(B, D))): print(f"{nm:<6}{ukur(S, t)}")
print("[3] Konstanta RRF dan bobot skor, gabungan dua himpunan pertanyaan"); t, B, D = skor(asli + ganti, 0); U = UJI; UJI = U + U
for k in (1, 10, 60, 300): print(f"RRF k={k:<4}{ukur(rrf(B, D, k), t)}")
for a in (0, .25, .5, .75, 1): print(f"bobot padat={a:<5}{ukur(a * nr(D) + (1 - a) * nr(B), t)}")
