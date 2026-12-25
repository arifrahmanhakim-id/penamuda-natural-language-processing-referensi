import numpy as np
from sentence_transformers import SentenceTransformer

KOLOM = ["Program", "Jenjang", "Biaya per semester", "Kuota", "Ruang"]
ISI = [["Sistem Informasi", "Sarjana", "7,5 juta", "120", "A201"],
       ["Informatika", "Sarjana", "8 juta", "150", "A305"],
       ["Informatika", "Magister", "12 juta", "30", "C110"],
       ["Akuntansi", "Sarjana", "6,5 juta", "90", "B102"],
       ["Manajemen", "Sarjana", "6 juta", "140", "B210"],
       ["Manajemen", "Magister", "11 juta", "40", "C212"],
       ["Teknik Industri", "Sarjana", "7 juta", "100", "D101"],
       ["Desain Komunikasi Visual", "Sarjana", "8,5 juta", "60", "E303"]]
TANYA = [("Berapa biaya kuliah S1 informatika?", 1), ("Berapa biaya magister informatika?", 2),
         ("Kuota mahasiswa baru akuntansi berapa?", 3), ("Di ruang mana kantor program manajemen S2?", 5),
         ("Biaya per semester sistem informasi", 0), ("Berapa kursi untuk jurusan DKV?", 7),
         ("Ruang program teknik industri di mana?", 6), ("Berapa biaya sarjana manajemen?", 4),
         ("Program mana yang berada di ruang A305?", 1), ("Kuota magister manajemen", 5)]
bentuk = {
  "Baris mentah": [" ".join(b) for b in ISI],
  "Kolom: nilai": ["; ".join(f"{k}: {v}" for k, v in zip(KOLOM, b)) for b in ISI],
  "Kalimat": [f"Program {p} jenjang {j} berbiaya {b} rupiah per semester, "
              f"memiliki kuota {k} mahasiswa, dan berkantor di ruang {r}."
              for p, j, b, k, r in ISI]}
enc = SentenceTransformer("sentence-transformers/"
                          "paraphrase-multilingual-MiniLM-L12-v2")
Q = enc.encode([q for q, _ in TANYA], normalize_embeddings=True)
for nama, T in bentuk.items():
    S = Q @ enc.encode(T, normalize_embeddings=True).T
    r = [1 + list(np.argsort(-s)).index(g) for s, (_, g) in zip(S, TANYA)]
    print(f"{nama:<13} Hit@1={np.mean(np.array(r) == 1):.1f} "
          f"MRR={np.mean(1/np.array(r)):.3f} peringkat={r}")
print(bentuk["Kolom: nilai"][1]); print(bentuk["Kalimat"][1])
