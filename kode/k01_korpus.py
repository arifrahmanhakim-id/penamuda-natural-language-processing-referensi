"""Bab 1 - Statistik korpus sederhana (Hukum Zipf dan Heaps).
Butuh koneksi internet untuk mengunduh artikel Wikipedia. Isi artikel dapat
berubah dari waktu ke waktu, sehingga angkanya bisa sedikit berbeda dari buku.
"""
import re
import requests
from collections import Counter

# 1. Unduh teks artikel melalui API Wikipedia
url = "https://id.wikipedia.org/w/api.php"
params = {"action": "query", "prop": "extracts", "explaintext": 1,
          "format": "json", "titles": "Bahasa_Indonesia"}
respon = requests.get(url, params=params,
                      headers={"User-Agent": "contoh-buku-nlp/1.0"})
halaman = next(iter(respon.json()["query"]["pages"].values()))
teks = halaman["extract"]

# 2. Tokenisasi sederhana: ambil deretan huruf a-z
token = re.findall(r"[a-z]+", teks.lower())
frekuensi = Counter(token)

# 3. Statistik dasar
N, V = len(token), len(frekuensi)
print(f"Token (N): {N}")
print(f"Tipe  (V): {V}")
print(f"TTR      : {V/N:.3f}")
for peringkat, (kata, f) in enumerate(frekuensi.most_common(10), 1):
    print(f"{peringkat:>2}. {kata:<10} {f}")

# --- Contoh pada satu paragraf pendek ---
paragraf = ("Bahasa Indonesia adalah bahasa resmi Republik Indonesia. "
            "Bahasa Indonesia berasal dari bahasa Melayu. "
            "Bahasa Melayu digunakan di banyak negara.")
token = re.findall(r"[a-z]+", paragraf.lower())
frek = Counter(token)
print("N =", len(token), "| V =", len(frek),
      "| TTR =", round(len(frek) / len(token), 3))
print(frek.most_common(5))
