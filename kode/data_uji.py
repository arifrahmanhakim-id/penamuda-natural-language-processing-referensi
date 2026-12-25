"""Pertanyaan uji, potongan teks pembukti (untuk evaluasi retrieval),
dan fakta kunci jawaban (setiap grup: salah satu alternatif harus muncul)."""
UJI = [
 ("Berapa SKS minimal untuk mengambil skripsi?", "minimal 110 SKS", [["110"]]),
 ("Berapa IPK minimum agar bisa mengambil skripsi?", "minimal 110 SKS", [["2,50", "2.50", "2,5", "2.5"]]),
 ("Berapa lama durasi sidang skripsi?", "Durasi sidang skripsi adalah 90 menit", [["90"]]),
 ("Berapa batas maksimal kemiripan naskah skripsi?", "tidak boleh melebihi 25 persen", [["25"]]),
 ("Kapan semester genap dimulai?", "semester genap dimulai pada bulan Februari", [["februari"]]),
 ("Berapa SKS yang boleh diambil jika IP saya 3,2?", "IP 3,00 atau lebih", [["24"]]),
 ("Berapa persen kehadiran minimal agar boleh ikut UAS?", "minimal 75 persen", [["75"]]),
 ("Apa syarat lulus cum laude?", "cum laude", [["3,51", "3.51"]]),
 ("Berapa lama paling lama masa studi sarjana?", "paling lama tujuh tahun",
  [["tujuh", "7"]]),
 ("Apakah saat cuti harus bayar UKT?", "tidak dikenakan kewajiban membayar UKT",
  [["tidak dikenakan", "tidak perlu", "tidak wajib", "tidak harus", "tidak membayar", "tidak dibebankan"]]),
 ("Berapa kali maksimal boleh cuti?", "paling banyak dua semester", [["dua", "2"]]),
 ("Berapa SKS total untuk lulus sarjana?", "minimal 144 SKS", [["144"]]),
 ("Kapan batas mengajukan keberatan nilai?", "tujuh hari setelah nilai diumumkan", [["tujuh", "7"]]),
 ("Nilai B setara angka mutu berapa?", "B setara 3,00", [["3,00", "3.00", "3,0", "3.0"]]),
 ("Berapa kali bimbingan skripsi minimal?", "minimal delapan kali", [["delapan", "8"]]),
 ("Kapan naskah revisi harus diserahkan setelah sidang?", "paling lambat 30 hari", [["30"]]),
 ("Bolehkah memakai ChatGPT untuk menulis skripsi?", "kecerdasan artifisial generatif", [["dinyatakan", "terbuka", "diungkapkan"]]),
 ("Apa hukuman jika menjiplak tugas kuliah?", "Sanksi plagiarisme pada tugas", [["nilai e", "e"]]),
 ("Kapan wisuda diadakan?", "Wisuda diselenggarakan", [["maret"], ["september"]]),
 ("Berapa jumlah penguji pada sidang?", "tiga orang penguji", [["tiga", "3"]]),
]
TAK_TERJAWAB = ["Berapa biaya UKT per semester?",
                "Siapa nama rektor universitas ini?",
                "Jam berapa perpustakaan buka pada hari Sabtu?"]
PENOLAKAN = "tidak tersedia"

import re

def muncul(alt, teks):
    """Cocokkan sebagai kata/angka utuh: '2' tidak cocok dengan '24'."""
    pola = r"(?<![\w,.])" + re.escape(alt) + r"(?![\w]|[,.]\d)"
    return re.search(pola, teks) is not None

def benar(jawaban, fakta):
    j = jawaban.lower()
    return all(any(muncul(alt, j) for alt in grup) for grup in fakta)
