import sys
from data_uji import UJI, benar
from slm import SLM

# Untuk setiap pertanyaan: satu jawaban benar dan satu jawaban salah
SALAH = ["Minimal 90 SKS.", "IPK minimal 3,00.", "Sidang berlangsung 60 menit.",
 "Maksimal 40 persen.", "Semester genap dimulai bulan April.", "Boleh mengambil 20 SKS.",
 "Kehadiran minimal 60 persen.", "IPK minimal 3,00.", "Paling lama lima tahun.",
 "Ya, UKT tetap harus dibayar penuh.", "Paling banyak empat semester.", "Minimal 120 SKS.",
 "Satu hari setelah nilai diumumkan.", "Nilai B setara 2,00.", "Minimal tiga kali.",
 "Paling lambat 90 hari.", "Boleh, tanpa perlu disebutkan.", "Hanya teguran lisan.",
 "Wisuda diadakan bulan Januari.", "Dua orang penguji."]
from rag_sederhana import baca_kalimat
teks = [c["teks"] for c in baca_kalimat("../data/panduan_akademik_fiktif.txt")]
bukti = [next(t for t in teks if p.lower() in t.lower()) for _, p, _ in UJI]

for nama in [a for a in sys.argv[1:] if a.endswith("Instruct")] or ["Qwen/Qwen2.5-1.5B-Instruct"]:
    m = SLM(nama); print("==", nama)
    # 1. Penilaian tunggal: apakah jawaban didukung sumber?
    T = {True: 0, False: 0}
    for (q, _, _), b, s in zip(UJI, bukti, SALAH):
        for j, ok in ((b, True), (s, False)):
            lp = m.logprob(f"Sumber: {b}\nPertanyaan: {q}\nJawaban: {j}\n"
                           "Apakah jawaban sesuai dengan sumber? Balas ya atau tidak.",
                           ["ya", "tidak"])
            T[ok] += (lp[0] > lp[1]) == ok
    print(f"tunggal: jawaban benar diterima {T[True]}/20, jawaban salah ditolak {T[False]}/20")
    # 2. Perbandingan berpasangan dengan urutan ditukar
    a_benar = b_benar = konsisten = 0
    for (q, _, _), b, s in zip(UJI, bukti, SALAH):
        def pilih(x, y):
            lp = m.logprob(f"Sumber: {b}\nPertanyaan: {q}\nJawaban A: {x}\n"
                    f"Jawaban B: {y}\n"
                           "Jawaban mana yang sesuai dengan sumber? Balas A atau B.",
                           ["A", "B"])
            return "A" if lp[0] > lp[1] else "B"
        p1, p2 = pilih(b, s) == "A", pilih(s, b) == "B"
        a_benar += p1; b_benar += p2; konsisten += p1 and p2
    print(f"berpasangan: benar di posisi A {a_benar}/20, di posisi B {b_benar}/20, "
          f"benar pada kedua urutan {konsisten}/20", flush=True)
