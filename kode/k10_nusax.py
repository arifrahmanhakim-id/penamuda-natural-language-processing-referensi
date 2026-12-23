import math, time, torch
from collections import Counter
from data_nusax import BAHASA, baca_nusax
from k10_terjemah import tok, mt, bleu

def chrf(kandidat, acuan, N=6, beta=2):
    P, R = [], []
    for n in range(1, N + 1):
        c = h = a = 0
        for x, y in zip(kandidat, acuan):
            x, y = x.replace(" ", ""), y.replace(" ", "")
            H = Counter(x[i:i+n] for i in range(len(x)-n+1))
            A = Counter(y[i:i+n] for i in range(len(y)-n+1))
            c += sum((H & A).values()); h += sum(H.values()); a += sum(A.values())
        P.append(c / h); R.append(c / a)
    p, r = sum(P) / N, sum(R) / N
    return (1 + beta**2) * p * r / (beta**2 * p + r)

def terjemah(T, balok, b=16):
    H = []
    for i in range(0, len(T), b):
        e = tok(T[i:i+b], return_tensors="pt", padding=True, truncation=True,
                max_length=128)
        with torch.no_grad():
            o = mt.generate(**e, num_beams=balok, max_new_tokens=100)
        H += tok.batch_decode(o, skip_special_tokens=True)
    return H

D = {b: baca_nusax(b, "test").set_index("id").text for b in BAHASA}
ids = [i for i in D["indonesian"].index if all(i in d.index for d in D.values())
       and len(D["indonesian"][i].split()) <= 25][:60]
acuan = [D["english"][i] for i in ids]; print(len(ids), "kalimat")
for b, balok in [("indonesian", 1), ("indonesian", 4), ("banjarese", 1),
                 ("minangkabau", 1), ("javanese", 1), ("sundanese", 1),
                 ("acehnese", 1), ("toba_batak", 1)]:
    t0 = time.time(); H = terjemah([D[b][i] for i in ids], balok)
    s, bp, _ = bleu(H, acuan)
    print(f"{BAHASA[b]:<12} balok={balok} BLEU={s:.3f} chrF={chrf(H, acuan):.3f} "
          f"BP={bp:.2f} {time.time()-t0:.0f} dtk", flush=True)
    if balok == 1 and b in ("indonesian", "javanese"):
        for i in (0, 1): print("   ", H[i][:95], "|", acuan[i][:95])
