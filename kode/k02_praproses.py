"""Bab 2 - Pipeline prapemrosesan teks bahasa Indonesia.
Pasang dulu:  pip install Sastrawi emoji pandas
"""
import re, html, unicodedata
import pandas as pd
import emoji
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

ulasan = [
    ("Barangnya BAGUS bgt!!! 😍😍 pengiriman jg cepet, mantap gan", "positif"),
    ("kecewa... barang tdk sesuai foto &amp; warnanya pudar 😡", "negatif"),
    ("Pelayanan seller ramah, respon cepat. Recommended 👍 https://toko.example.id/promo", "positif"),
    ("pengirimannya lamaaaa bgt, udh 2 minggu blm sampe", "negatif"),
    ("<p>Kualitas oke untuk harga segini</p>", "positif"),
    ("Tidak bagus, jahitannya lepas setelah dicuci 1x", "negatif"),
    ("@tokobaju tolong cek pesanan saya #kecewa", "negatif"),
    ("mantappp, sesuai deskripsi. bakal order lg 🙏", "positif"),
    ("Kurang puas, ukurannya kekecilan", "negatif"),
    ("BARANG SAMPAI DENGAN SELAMAT, PACKING RAPI", "positif"),
    ("gak sesuai pesanan, minta retur tp gak dibales", "negatif"),
    ("Harga murah kualitas bintang 5 ⭐⭐⭐⭐⭐", "positif"),
    ("Barangnya bagus, tapi pengirimannya lama", "positif"),
    ("Produk rusak saat diterima. Sangat mengecewakan!!!", "negatif"),
    ("Pengemasan aman, barang original 100%", "positif"),
    ("kurir nya kasar, barang penyok 😤", "negatif"),
    ("Mantap, anak saya suka sekali dgn mainannya", "positif"),
    ("Tdk recommended. Bahan tipis & mudah robek", "negatif"),
    ("Pengiriman cepat, penjual responsif. Terima kasih!", "positif"),
    ("Pengiriman cepat, penjual responsif. Terima kasih!", "positif"),
]
df = pd.DataFrame(ulasan, columns=["teks", "label"])

def bersihkan_html(teks: str) -> str:
    """Mengubah entitas HTML (&amp; -> &) lalu membuang tag <...>."""
    teks = html.unescape(teks)
    return re.sub(r"<[^>]+>", " ", teks)

def normalisasi_unicode(teks: str) -> str:
    return unicodedata.normalize("NFKC", teks)

contoh = "<p>Kualitas oke &amp; harga \uff4d\uff55\uff52\uff41\uff48</p>"
print(normalisasi_unicode(bersihkan_html(contoh)))

POLA_URL = re.compile(r"https?://\S+|www\.\S+")
POLA_MENTION = re.compile(r"@\w+")
POLA_HASHTAG = re.compile(r"#(\w+)")

def case_folding(teks: str) -> str:
    return teks.lower()

def ganti_entitas(teks: str) -> str:
    teks = POLA_URL.sub(" <url> ", teks)
    teks = POLA_MENTION.sub(" <user> ", teks)
    teks = POLA_HASHTAG.sub(r" \1 ", teks)
    return teks

print(ganti_entitas(case_folding(
    "@tokobaju tolong cek https://toko.example.id #Kecewa")))

def emoji_ke_teks(teks: str) -> str:
    teks = emoji.demojize(teks, delimiters=(" emoji_", " "))
    return teks.replace("-", "_")

def buang_emoji(teks: str) -> str:
    return emoji.replace_emoji(teks, replace=" ")

s = "Barangnya bagus 😍😍 tapi kurirnya 😤"
print("terjemah:", emoji_ke_teks(s))
print("buang   :", buang_emoji(s))

def kurangi_huruf_berulang(teks: str) -> str:
    return re.sub(r"(\w)\1{2,}", r"\1\1", teks)

def buang_angka(teks: str) -> str:
    return re.sub(r"\d+", " ", teks)

def buang_tanda_baca(teks: str) -> str:
    # pertahankan < dan > agar token <url> dan <user> tidak rusak
    return re.sub(r"[^\w\s<>]", " ", teks)

def rapikan_spasi(teks: str) -> str:
    return re.sub(r"\s+", " ", teks).strip()

s = "pengirimannya lamaaaa bgt!!! udh 2 minggu..."
print(rapikan_spasi(buang_tanda_baca(kurangi_huruf_berulang(s))))

def tokenisasi_spasi(teks: str) -> list[str]:
    return teks.split()

POLA_TOKEN = re.compile(r"<\w+>|\w+|[^\w\s]")
def tokenisasi_regex(teks: str) -> list[str]:
    return POLA_TOKEN.findall(teks)

KAMUS_SLANG = {
    "bgt": "banget", "jg": "juga", "tdk": "tidak", "gak": "tidak",
    "ga": "tidak", "udh": "sudah", "blm": "belum", "sampe": "sampai",
    "tp": "tapi", "lg": "lagi", "dgn": "dengan", "cepet": "cepat",
    "dibales": "dibalas", "gan": "juragan", "mantapp": "mantap",
    "lamaa": "lama", "nya": "",
}

def normalisasi_slang(tokens: list[str]) -> list[str]:
    hasil = [KAMUS_SLANG.get(t, t) for t in tokens]
    return [t for t in hasil if t]          # buang entri kosong

print(normalisasi_slang("pengiriman lamaa bgt udh blm sampe".split()))

STOPWORD_SASTRAWI = set(StopWordRemoverFactory().get_stop_words())
NEGASI = {"tidak", "bukan", "belum", "jangan", "kurang", "tanpa"}
PENTING = ["lama", "sampai", "tapi", "baik", "mau", "bisa"]

print(len(STOPWORD_SASTRAWI))
print(sorted(NEGASI & STOPWORD_SASTRAWI))
print([k for k in PENTING if k in STOPWORD_SASTRAWI])

STOPWORD_AMAN = STOPWORD_SASTRAWI - NEGASI

def buang_stopword(tokens, daftar=STOPWORD_AMAN):
    return [t for t in tokens if t not in daftar]

stemmer = StemmerFactory().create_stemmer()
for kata in ["pengiriman", "pelayanannya", "mempermainkan", "keberhasilan",
             "penjual", "perancang", "beruang", "menikmati", "segini"]:
    print(f"{kata:<14} -> {stemmer.stem(kata)}")

from functools import lru_cache

@lru_cache(maxsize=None)
def stem_kata(kata: str) -> str:
    if kata.startswith("<") or kata.startswith("emoji_"):
        return kata                  # lindungi token penanda
    return stemmer.stem(kata)

def stemming(tokens):
    return [stem_kata(t) for t in tokens]

class PipelinePraproses:
    """Prapemrosesan teks bahasa Indonesia yang dapat dikonfigurasi."""

    def __init__(self, emoji_mode="teks", slang=True, stopword=True,
                 jaga_negasi=True, stem=True, buang_angka=True):
        self.emoji_mode = emoji_mode        # "teks", "buang", atau None
        self.slang = slang
        self.stopword = stopword
        self.daftar_stop = STOPWORD_AMAN if jaga_negasi else STOPWORD_SASTRAWI
        self.stem = stem
        self.buang_angka = buang_angka

    def bersihkan(self, teks: str) -> str:        # tahap string (1-8)
        teks = bersihkan_html(teks)
        teks = normalisasi_unicode(teks)
        teks = case_folding(teks)
        teks = ganti_entitas(teks)
        if self.emoji_mode == "teks":
            teks = emoji_ke_teks(teks)
        elif self.emoji_mode == "buang":
            teks = buang_emoji(teks)
        teks = kurangi_huruf_berulang(teks)
        if self.buang_angka:
            teks = buang_angka(teks)
        teks = buang_tanda_baca(teks)
        return rapikan_spasi(teks)

    def tokens(self, teks: str) -> list[str]:     # tahap token (9-12)
        toks = tokenisasi_spasi(self.bersihkan(teks))
        if self.slang:
            toks = normalisasi_slang(toks)
        if self.stopword:
            toks = buang_stopword(toks, self.daftar_stop)
        if self.stem:
            toks = stemming(toks)
        return toks

    def __call__(self, teks: str) -> str:
        return " ".join(self.tokens(teks))

pipa = PipelinePraproses()            # konfigurasi untuk sentimen
for t in df.teks[[0, 1, 3]]:
    print(repr(t), "\n  ->", repr(pipa(t)))

df["bersih"] = df.teks.apply(pipa)
df_final = df.drop_duplicates(subset="bersih")
df_final = df_final[df_final.bersih.str.len() > 0].reset_index(drop=True)
df_final.to_csv("ulasan_bersih.csv", index=False)
print("Tersimpan: ulasan_bersih.csv,", len(df_final), "ulasan")

PENGECUALIAN = {
    "menangis": "tangis",
    "perancang": "rancang",
    "segini": "segini",               # kata ini tidak perlu di-stem
    "diperjualbelikan": "jual beli",
}

def stem_dengan_pengecualian(kata: str) -> str:
    return PENGECUALIAN.get(kata, stemmer.stem(kata))

for k in ["menangis", "perancang", "segini", "diperjualbelikan", "pengiriman"]:
    print(f"{k:<17} Sastrawi: {stemmer.stem(k):<17} perbaikan: "
          f"{stem_dengan_pengecualian(k)}")

DIPERTAHANKAN = {"tapi", "tetapi", "namun", "lama", "baik", "sangat", "sekali"}
STOPWORD_SENTIMEN = STOPWORD_AMAN - DIPERTAHANKAN

class PipelineSentimen(PipelinePraproses):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.daftar_stop = STOPWORD_SENTIMEN

pipa2 = PipelineSentimen()
print(pipa2("Barangnya bagus, tapi pengirimannya lama"))
print(pipa2("Pengirimannya sangat lama, namun barangnya baik"))

# --- Dampak setiap tahap terhadap ukuran kosakata (Gambar reduksi kosakata) ---
from collections import Counter
def ukuran_kosakata(fn) -> int:
    kosakata = Counter()
    for t in df.teks:
        kosakata.update(fn(t))
    return len(kosakata)

tahapan = {
    "0. mentah (split spasi)": lambda t: t.split(),
    "1. + bersihkan & lower":  lambda t: PipelinePraproses(slang=False, stopword=False, stem=False).tokens(t),
    "2. + normalisasi slang":  lambda t: PipelinePraproses(stopword=False, stem=False).tokens(t),
    "3. + stopword (aman)":    lambda t: PipelinePraproses(stem=False).tokens(t),
    "4. + stemming":           lambda t: PipelinePraproses().tokens(t),
}
hasil = pd.DataFrame(
    [(nama, ukuran_kosakata(fn)) for nama, fn in tahapan.items()],
    columns=["tahap", "ukuran_kosakata"],
)
hasil["reduksi_%"] = (100 * (1 - hasil.ukuran_kosakata / hasil.ukuran_kosakata.iloc[0])).round(1)
print(hasil.to_string(index=False))
