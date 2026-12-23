import json, re, sys
from pydantic import BaseModel, Field, ValidationError
from slm import SLM

class Pesanan(BaseModel):
    barang: str = Field(min_length=1)
    jumlah: int = Field(ge=1)
    harga_satuan: int = Field(ge=0)

DATA = [("Tolong kirim 3 buku tulis, harganya 5000 per buah.", "buku tulis", 3, 5000),
 ("Saya pesan dua kemeja putih seharga Rp120.000 satuannya.", "kemeja putih", 2, 120000),
 ("Mau beli kopi bubuk 5 bungkus ya, sebungkus 18 ribu.", "kopi bubuk", 5, 18000),
 ("Order sepatu lari 1 pasang, 450rb.", "sepatu lari", 1, 450000),
 ("Harga payung 35.000, saya ambil empat.", "payung", 4, 35000),
 ("Beli 10 pensil @2500.", "pensil", 10, 2500),
 ("Minta selusin telur, per butirnya 2.500 rupiah.", "telur", 12, 2500),
 ("Kak, tas ransel hitam satu aja yang 275.000.", "tas ransel hitam", 1, 275000),
 ("Pesan 6 botol madu, Rp85.000 per botol.", "madu", 6, 85000),
 ("Saya jadi ambil 2 kipas angin yang harganya 1,2 juta.", "kipas angin", 2, 1200000)]
MINTA = ('Ubah pesanan menjadi JSON dengan kunci "barang" (teks), "jumlah" (bilangan bulat), '
         'dan "harga_satuan" (bilangan bulat dalam rupiah). Tulis JSON saja.\n')
CONTOH = ('Pesanan: Saya mau 7 gelas kaca, satunya 15 ribu.\n'
          '{"barang": "gelas kaca", "jumlah": 7, "harga_satuan": 15000}\n')

def baca(t):
    """Ambil JSON pertama lalu periksa jenis dan batas nilainya."""
    m = re.search(r"\{.*?\}", t, re.S)
    if not m: raise ValueError("tidak ada JSON")
    return Pesanan(**json.loads(m[0]))

for nama in sys.argv[1:] or ["Qwen/Qwen2.5-0.5B-Instruct"]:
    m = SLM(nama); print("==", nama)
    for cara, awal in (("tanpa contoh", MINTA), ("satu contoh", MINTA + CONTOH)):
        sah, k, salah = 0, dict(barang=0, jumlah=0, harga_satuan=0), []
        for t, b, j, h in DATA:
            try: p = baca(m.tulis(f"{awal}Pesanan: {t}\n", 60))
            except (ValueError, TypeError, ValidationError): continue
            sah += 1; benar = [p.barang.lower() == b, p.jumlah == j, p.harga_satuan == h]
            for n, o in zip(k, benar): k[n] += o
            if not all(benar): salah.append((t, p.barang, p.jumlah, p.harga_satuan))
        print(f"{cara}: sah {sah}/10, benar: barang {k['barang']}, jumlah {k['jumlah']}, "
              f"harga {k['harga_satuan']}", flush=True)
    for s in salah[:4]: print("  ", s)
