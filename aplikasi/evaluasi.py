"""Evaluasi pencari pada chatbot Tanya Ulasan: python evaluasi.py
Nomor jawaban menunjuk urutan ulasan dalam contoh_ulasan.csv."""
import time, numpy as np, pandas as pd
from inti import Pencari

SAMA = {"parkirnya luas atau tidak": [18], "toiletnya kotor": [14], "rasa kopinya": [30], "harga paket keluarga": [35],
        "sambalnya hambar": [47], "ada kursi bayi": [54], "musiknya keras": [41], "sakit perut setelah makan": [28],
        "reservasi tidak tercatat": [34], "porsinya kecil": [25]}
LAIN = {"tempat meninggalkan mobil": [18], "ruangannya gerah": [49], "terlalu bising": [41], "booking hilang": [34],
        "ayamnya belum matang": [36], "kena racun makanan": [28, 23], "pegawainya tidak sopan": [8, 52],
        "fasilitas untuk difabel": [54], "antar ke rumah kelamaan": [23], "bisa bayar tanpa uang kertas": [38]}
LUAR = ["harga saham hari ini", "cara mendaftar kuliah", "jadwal kereta ke jakarta", "siapa presiden pertama", "resep membuat kue bolu",
        "cuaca besok pagi", "cara mengganti ban mobil", "hasil pertandingan bola semalam", "obat untuk sakit kepala", "berapa luas pulau jawa"]
ATUR = [("meja makan jorok", 1), ("es yang segar", 1), ("uang kembalian salah", 1), ("ada tempat salat", 1), ("kasirnya galak", 1), ("cocok buat foto", 1),
        ("film terbaru di bioskop", 0), ("cara membuat paspor", 0), ("nilai tukar dolar", 0), ("rumus luas lingkaran", 0),
        ("jadwal ujian sekolah", 0), ("lirik lagu daerah", 0)]

if __name__ == "__main__":
    teks = pd.read_csv("contoh_ulasan.csv").teks.tolist()
    t = time.time(); p = Pencari(teks); print(f"memuat model dan menyandi {len(teks)} ulasan: {time.time() - t:.1f} dtk")
    a = [(p.kemiripan(q).max(), y) for q, y in ATUR]
    calon = sorted(s for s, _ in a)
    ambang = max(calon, key=lambda x: (sum((s >= x) == bool(y) for s, y in a), x))
    print(f"ambang dari {len(ATUR)} soal pengaturan={ambang:.2f}")
    for cara in ("bm25", "transformer", "gabungan"):
        h = [np.mean([bool(set(p.cari(q, 3, cara) + 1) & set(g)) for q, g in S.items()]) for S in (SAMA, LAIN)]
        print(f"{cara:<12} Hit@3 kata sama={h[0]:.2f}  kata lain={h[1]:.2f}  semua={np.mean(h):.2f}")
    print(f"ditolak dengan benar={sum(p.kemiripan(q).max() < ambang for q in LUAR)}/{len(LUAR)}, "
          f"ditolak keliru={sum(p.kemiripan(q).max() < ambang for q in (*SAMA, *LAIN))}/{len(SAMA) + len(LAIN)}")
    w = []
    for q in (*SAMA, *LAIN):
        t = time.perf_counter(); p.cari(q); w.append((time.perf_counter() - t) * 1e3)
    print(f"waktu mencari p50={np.percentile(w, 50):.0f} md, p95={np.percentile(w, 95):.0f} md")
    print("gagal:", [q for q, g in {**SAMA, **LAIN}.items() if not set(p.cari(q, 3) + 1) & set(g)])
