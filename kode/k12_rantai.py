import re, sys, time
from slm import SLM

SOAL = [("Rina membeli 3 buku seharga 25000 rupiah per buku dan sebuah pena 5000 rupiah. Berapa rupiah yang dibayar Rina?", 80000),
 ("Sebuah kelas berisi 32 siswa. Jika 14 siswa laki-laki, berapa siswa perempuan?", 18),
 ("Bus membawa 45 penumpang. Di halte pertama turun 12 orang dan naik 7 orang. Berapa penumpang sekarang?", 40),
 ("Pak Budi memanen 240 mangga dan mengemasnya ke dalam kotak berisi 12 mangga. Berapa kotak yang diperlukan?", 20),
 ("Harga sepatu 200000 rupiah mendapat potongan 25 persen. Berapa harga setelah potongan?", 150000),
 ("Siti membaca 15 halaman setiap hari. Berapa halaman yang dibaca Siti dalam 2 minggu?", 210),
 ("Sebuah tangki berisi 500 liter air. Setiap jam terpakai 35 liter. Berapa liter sisa air setelah 6 jam?", 290),
 ("Andi berumur 12 tahun. Umur ayahnya 3 kali umur Andi. Berapa umur ayahnya 5 tahun lagi?", 41),
 ("Toko menjual 18 roti pada pagi hari dan dua kali lipatnya pada sore hari. Berapa roti terjual seluruhnya?", 54),
 ("Perjalanan 180 kilometer ditempuh dalam 3 jam. Berapa kecepatan rata-rata dalam kilometer per jam?", 60),
 ("Dina punya 50 permen, membagi rata kepada 8 teman, lalu menyimpan sisanya. Berapa sisa permen Dina?", 2),
 ("Sebuah persegi panjang memiliki panjang 14 meter dan lebar 9 meter. Berapa kelilingnya?", 46),
 ("Tiga pekerja masing-masing dibayar 75000 rupiah per hari selama 4 hari. Berapa total upahnya?", 900000),
 ("Air mendidih pada pukul 7.45 setelah dipanaskan 20 menit. Setelah 90 menit sejak mendidih, menit ke berapa sejak mulai dipanaskan?", 110),
 ("Gudang menyimpan 1200 karung. Senin keluar 350 karung, Selasa masuk 200 karung. Berapa karung sekarang?", 1050),
 ("Satu lusin telur 30000 rupiah. Berapa harga 5 butir telur?", 12500),
 ("Nilai ujian Tono 70, 85, dan 91. Berapa rata-ratanya?", 82),
 ("Sepeda menempuh 12 kilometer per jam selama 2,5 jam. Berapa kilometer jaraknya?", 30),
 ("Dari 80 peserta, 45 persen lulus. Berapa peserta yang tidak lulus?", 44),
 ("Ibu membeli 2 kilogram gula seharga 17000 rupiah per kilogram dan membayar dengan uang 50000 rupiah. Berapa kembaliannya?", 16000)]
CARA = {"langsung": ("Jawab hanya dengan satu angka tanpa penjelasan.", 12),
        "bertahap": ("Kerjakan langkah demi langkah secara singkat, lalu tutup "
                     "dengan baris 'Jawaban: <angka>'.", 220)}

def angka(t):
    t = t.split("Jawaban")[-1] if "Jawaban" in t else t
    x = re.findall(r"\d[\d.,]*", t)
    if not x: return None
    x = x[-1].strip(".,"); x = re.sub(r"[.,](?=\d{3}(\D|$))", "", x)
    try: return float(x.replace(",", "."))
    except ValueError: return None

for nama in [a for a in sys.argv[1:] if a.endswith("Instruct")] or ["Qwen/Qwen2.5-0.5B-Instruct"]:
    m = SLM(nama); print("==", nama)
    for cara, (perintah, maks) in CARA.items():
        t0 = time.time(); H = [m.tulis(f"{s}\n{perintah}", maks) for s, _ in SOAL]
        ok = [angka(h) == j for h, (_, j) in zip(H, SOAL)]
        print(f"{cara}: benar {sum(ok)}/{len(SOAL)}, {(time.time()-t0)/len(SOAL):.1f} dtk/soal",
              flush=True)
        if cara == "bertahap": print("--- contoh:", H[2], "\n--- salah:",
              next((h for h, o in zip(H, ok) if not o), "-"))
