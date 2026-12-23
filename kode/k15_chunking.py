import re

def chunk_karakter(teks, ukuran=300, tumpang=50):
    """Potong teks menjadi chunk berukuran tetap dengan tumpang tindih."""
    teks = re.sub(r"\s+", " ", teks).strip()
    hasil, mulai = [], 0
    while mulai < len(teks):
        hasil.append(teks[mulai:mulai + ukuran])
        if mulai + ukuran >= len(teks):
            break
        mulai += ukuran - tumpang
    return hasil

def chunk_kalimat(teks, maks_karakter=300):
    """Gabungkan kalimat utuh hingga batas karakter, tanpa memotong kalimat."""
    kalimat = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", teks).strip())
    hasil, saat_ini = [], ""
    for k in kalimat:
        if saat_ini and len(saat_ini) + 1 + len(k) > maks_karakter:
            hasil.append(saat_ini)
            saat_ini = k
        else:
            saat_ini = (saat_ini + " " + k).strip()
    if saat_ini:
        hasil.append(saat_ini)
    return hasil

if __name__ == "__main__":
    teks = open("../data/panduan_akademik_fiktif.txt", encoding="utf-8").read()
    print("Panjang dokumen:", len(teks), "karakter")
    a = chunk_karakter(teks, 300, 50)
    b = chunk_kalimat(teks, 300)
    print("Chunk karakter (300/50):", len(a), "| Chunk kalimat (<=300):", len(b))
    print("\nContoh chunk karakter ke-4:\n", a[3])
    print("\nContoh chunk kalimat ke-4:\n", b[3])
