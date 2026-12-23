"""Pembaca treebank Universal Dependencies (format CoNLL-U)."""
def baca_ud(bagian):
    kalimat, kini = [], []
    for b in open(f"../data/ud_{bagian}.conllu", encoding="utf-8"):
        if b.strip() == "" and kini:
            kalimat.append(kini); kini = []
        elif b[0].isdigit():
            k = b.rstrip("\n").split("\t")
            if k[0].isdigit():        # lewati token gabungan (3-4)
                kini.append(dict(kata=k[1], pos=k[3], induk=int(k[6]),
                                 rel=k[7].split(":")[0]))
    return kalimat
