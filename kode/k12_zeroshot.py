import sys, time, numpy as np
from sklearn.metrics import accuracy_score, f1_score
from data_smsa import latih, uji
from slm import SLM

PILIHAN = ["positif", "negatif", "netral"]
KE = dict(zip(PILIHAN, ["positive", "negative", "neutral"]))
S = uji.groupby("label").sample(40, random_state=0)        # 120 ulasan seimbang
C = latih[latih.teks.str.split().str.len().between(5, 25)]
contoh = {k: C.groupby("label").sample(k, random_state=1).sample(frac=1, random_state=1)
          for k in (1, 3)}
balik = {v: k for k, v in KE.items()}

def prompt(t, k):
    s = ("Tentukan sentimen ulasan. "
         "Jawab satu kata: positif, negatif, atau netral.\n\n")
    if k:
        for x, y in zip(contoh[k].teks, contoh[k].label):
            s += f"Ulasan: {x}\nSentimen: {balik[y]}\n\n"
    return s + f"Ulasan: {' '.join(t.split()[:60])}\nSentimen:"

for nama in [a for a in sys.argv[1:] if a.endswith("Instruct")] or ["Qwen/Qwen2.5-0.5B-Instruct"]:
    m = SLM(nama); print("==", nama)
    for k in (0, 1, 3):
        t0 = time.time()
        L = np.array([m.logprob(prompt(t, k), PILIHAN) for t in S.teks])
        kosong = np.array(m.logprob(prompt("-", k), PILIHAN))   # masukan tanpa isi
        for cara, X in (("mentah", L), ("kalibrasi", L - kosong)):
            p = [KE[PILIHAN[i]] for i in X.argmax(1)]
            n = [p.count(KE[q]) for q in PILIHAN]
            print(f"{3*k} contoh, {cara:<9} akurasi={accuracy_score(S.label, p):.3f} "
                  f"F1={f1_score(S.label, p, average='macro'):.3f} tebakan={n} "
                  f"{(time.time()-t0)/len(S):.2f} dtk", flush=True)
