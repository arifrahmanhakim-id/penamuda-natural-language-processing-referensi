"""Logika aplikasi Meja Ulasan, terpisah dari tampilannya agar dapat diuji."""
import re
import numpy as np, pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

NAMA = {"negative": "negatif", "neutral": "netral", "positive": "positif"}
HENTI = set("apa apakah saya siapa bagaimana berapa yang dan di ke dari untuk dengan tentang soal pada ini itu ada "
            "saja paling banyak ulasan pelanggan mereka kata".split())
ARAH = {"keluhan": "negatif", "keluhkan": "negatif", "mengeluh": "negatif", "dikeluhkan": "negatif", "negatif": "negatif",
        "buruk": "negatif", "pujian": "positif", "memuji": "positif", "dipuji": "positif", "disukai": "positif", "positif": "positif"}
kata = lambda t: [re.sub("(?<=....)nya$", "", w) for w in re.findall(r"\w+", str(t).lower())]  # menunya = menu

class Pencari:
    """Transformer Sentence-BERT mencari makna yang dekat. BM25 disertakan sebagai pembanding."""
    MODEL = ("sentence-transformers/"
             "paraphrase-multilingual-MiniLM-L12-v2")
    def __init__(self, teks, model=None):
        self.model = model or SentenceTransformer(self.MODEL)
        self.V = self.vektor(teks)
        self.bm25 = BM25Okapi([kata(t) for t in teks])

    def vektor(self, teks):
        return self.model.encode(teks, normalize_embeddings=True)

    def kemiripan(self, tanya):
        return self.V @ self.vektor(tanya)

    def cari(self, tanya, k=3, cara="transformer"):
        padat, leksikal = self.kemiripan(tanya), self.bm25.get_scores([w for w in kata(tanya) if w not in HENTI])
        urut = lambda s: np.argsort(np.argsort(-s, kind="stable"), kind="stable")
        rrf = 1 / (61 + urut(padat)) + np.where(leksikal > 0, 1 / (61 + urut(leksikal)), 0)
        skor = {"bm25": leksikal, "transformer": padat, "gabungan": rrf}[cara]
        return np.array([i for i in np.argsort(-skor, kind="stable")[:k] if skor[i] > 0], int)

def susun(model, teks, putusan=None, ambang=0.80):
    """Ulasan yang paling mungkin negatif diletakkan di atas."""
    P, k = model.predict_proba(teks), list(model.classes_)
    d = pd.DataFrame({"datang": range(1, len(teks) + 1), "ulasan": teks,
                      "kegentingan": P[:, k.index("negative")].round(3),
                      "usulan": [NAMA[k[i]] for i in P.argmax(1)],
                      "ragu": P.max(1) < ambang})
    d["putusan"] = putusan             # diisi petugas, bukan model
    d = d.sort_values("kegentingan", ascending=False)
    return d.reset_index(drop=True)

def jawab(tanya, d, pencari, k=3, ambang=0.49):
    """Menjawab dengan kutipan ulasan. Tidak ada kalimat yang dikarang oleh model."""
    arah = next((ARAH[w] for w in kata(tanya) if w in ARAH), None)
    inti = re.sub(rf"^(apa(kah)?\s+)?(saja\s+)?({'|'.join(ARAH)})\s*(tentang|soal|mengenai)?\s*", "", tanya.lower()).strip(" ?")
    mirip = pd.Series(pencari.kemiripan(inti or tanya), index=range(1, len(d) + 1))     # indeks = nomor datang
    d = d.assign(mirip=d.datang.map(mirip), nada=d.putusan.fillna(d.usulan))
    if inti: d = d[d.mirip >= ambang]
    if d.empty: return "Ulasan yang ada tidak membahas hal itu.", d
    if arah: d = d[d.nada == arah]
    if d.empty: return f"Tidak ditemukan ulasan {arah} yang cukup dekat dengan pertanyaan itu.", d
    pilih = d.nlargest(k, "mirip" if inti else "kegentingan")
    n = pilih.nada.value_counts()
    return f"Berikut {len(pilih)} ulasan terdekat, yaitu " + ", ".join(f"{v} {x}" for x, v in n.items()) + ".", pilih

def dampak(d, kapasitas):
    """Banyaknya ulasan negatif, menurut petugas, yang terjangkau dalam sehari."""
    neg = d.putusan == "negatif"
    return {"negatif": int(neg.sum()), "urut datang": int((neg & (d.datang <= kapasitas)).sum()),
            "aplikasi": int(neg.head(kapasitas).sum()), "diterima": float((d.putusan == d.usulan).mean())}
