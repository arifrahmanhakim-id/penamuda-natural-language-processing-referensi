import re
POLA = [("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
        ("NIK", r"\b\d{16}\b"),
        ("TELEPON", r"(?:\+62|\b62|\b0)[ -]?8\d{1,2}(?:[ -]?\d{3,4}){2}\b"),
        ("KARTU", r"\b(?:\d{4}[ -]){3}\d{4}\b")]
def samarkan(t):
    n = {}
    for nama, p in POLA:
        t, k = re.subn(p, f"<{nama}>", t)
        if k: n[nama] = k
    return t, n

contoh = [  # seluruh data di bawah ini rekaan
 "Hubungi saya di 0812-3456-7890 atau budi.contoh@example.com ya",
 "NIK 3201010101900001 atas nama Siti, telepon +62 811 1234 567",
 "Bayar pakai kartu 4000 1234 5678 9010 gagal terus",
 "Pesanan 081234 belum sampai sejak tanggal 12",
 "Nomor saya nol delapan satu dua, sisanya lewat pesan pribadi",
 "Rumah saya di Jalan Melati nomor 5, depan masjid"]
for t in contoh:
    h, n = samarkan(t); print(h, n)
from data_smsa import latih
j = {}
for t in latih.teks:
    for k, v in samarkan(t)[1].items(): j[k] = j.get(k, 0) + v
print("Temuan pada 11.000 ulasan SmSA:", j)
