"""Fungsi evaluasi RAG: metrik retrieval dan metrik jawaban."""
import re, time
from data_uji import UJI, TAK_TERJAWAB, PENOLAKAN, benar

def angka(teks):
    return set(re.findall(r"\d+(?:[.,]\d+)?", teks))

def evaluasi(sistem, catat=None):
    hasil = {"benar": 0, "hit": 0, "setia": 0, "tolak": 0, "waktu": []}
    for tanya, bukti, fakta in UJI:
        t0 = time.time()
        jawaban, konteks = sistem.tanya(tanya)
        hasil["waktu"].append(time.time() - t0)
        teks_konteks = " ".join(c["teks"] for c in konteks)
        hasil["hit"] += bukti.lower() in teks_konteks.lower()    # Hit@k
        hasil["benar"] += benar(jawaban, fakta)                  # ketepatan
        hasil["setia"] += angka(jawaban) <= angka(teks_konteks)  # kesetiaan angka
        if catat is not None:
            catat.append({"tanya": tanya, "jawab": jawaban,
                          "benar": benar(jawaban, fakta)})
    for tanya in TAK_TERJAWAB:
        jawaban, _ = sistem.tanya(tanya)
        hasil["tolak"] += PENOLAKAN in jawaban.lower()
        if catat is not None:
            catat.append({"tanya": tanya, "jawab": jawaban,
                          "benar": PENOLAKAN in jawaban.lower()})
    n = len(UJI)
    return {"Hit@k": hasil["hit"] / n, "Ketepatan": hasil["benar"] / n,
            "Kesetiaan angka": hasil["setia"] / n,
            "Penolakan benar": f"{hasil['tolak']}/{len(TAK_TERJAWAB)}",
            "Rata-rata waktu (dtk)": sum(hasil["waktu"]) / n}
