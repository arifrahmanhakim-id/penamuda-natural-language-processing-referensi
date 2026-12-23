"""Pembaca data berlabel per token (satu token per baris)."""
def baca_kalimat(path):
    kalimat, kini = [], []
    for baris in open(path, encoding="utf-8"):
        if baris.strip():
            kini.append(tuple(baris.rstrip("\n").split("\t")))
        elif kini:
            kalimat.append(kini); kini = []
    return kalimat + ([kini] if kini else [])
