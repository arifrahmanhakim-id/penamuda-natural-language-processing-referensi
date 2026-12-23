import re, numpy as np
from rag_sederhana import baca_kalimat, Retriever, Generator
from data_uji import UJI

chunks = baca_kalimat("../data/panduan_akademik_fiktif.txt")
ret, gen = Retriever(chunks), Generator()
sandi = lambda t: ret.encoder.encode(t, normalize_embeddings=True)

print("== Pertanyaan lanjutan ==")
lalu = "Berapa kali maksimal boleh mengambil cuti akademik?"
lanjut = "Apakah selama itu tetap membayar UKT?"
bukti = "tidak dikenakan kewajiban membayar"
pesan = [{"role": "user", "content":
    "Tulis ulang pertanyaan kedua agar jelas tanpa pertanyaan pertama. "
    f"Tulis pertanyaannya saja.\nPertama: {lalu}\nKedua: {lanjut}"}]
varian = {"Apa adanya": lanjut, "Digabung": lalu + " " + lanjut,
          "Ditulis ulang SLM": gen.jawab(pesan)}
for n, q in varian.items():
    p = [bukti in chunks[i]["teks"] for i in ret.peringkat_hibrida(q)]
    print(f"{n:<18} peringkat bukti={p.index(True)+1:<3} | {q[:80]}")

print("\n== Tembolok semantik ==")
sama = [("Berapa SKS minimal untuk mengambil skripsi?",
         "Minimal berapa SKS supaya bisa ambil skripsi?"),
        ("Kapan wisuda diadakan?", "Wisuda dilaksanakan bulan apa?"),
        ("Berapa lama durasi sidang skripsi?",
         "Sidang skripsi berlangsung berapa menit?"),
        ("Berapa kali maksimal boleh cuti?",
         "Cuti paling banyak boleh berapa kali?")]
beda = [("Berapa SKS minimal untuk mengambil skripsi?",
         "Berapa SKS total untuk lulus sarjana?"),
        ("Kapan semester genap dimulai?", "Kapan semester ganjil dimulai?"),
        ("Berapa lama durasi sidang skripsi?",
         "Berapa lama batas penyelesaian skripsi?"),
        ("Syarat predikat cum laude apa?",
         "Syarat predikat memuaskan apa?")]
s = lambda P: np.array([float(a @ b) for a, b in
                        (sandi(list(p)) for p in P)])
S, B = s(sama), s(beda)
print("maksud sama :", S.round(3)); print("maksud beda :", B.round(3))
for t in (0.7, 0.8, 0.9, 0.95):
    print(f"ambang {t:.2f}: tepat pakai={int((S >= t).sum())}/4  "
          f"salah pakai={int((B >= t).sum())}/4")

print("\n== Sitasi otomatis ==")
def sitasi(jawaban, konteks):
    v = sandi([jawaban] + [c["teks"] for c in konteks])
    k = v[1:] @ v[0]; return int(k.argmax()) + 1, float(k.max())
k = ret.cari("Berapa lama durasi sidang skripsi?")
for j in ["Durasi sidang skripsi 90 menit.", "Biaya parkir 5 ribu rupiah."]:
    i, w = sitasi(j, k)
    print(f"{j:<32} -> [{i}] {w:.2f}  {k[i-1]['teks'][:40]}...")
