"""Bab 10: lebar balok, garis dasar metrik, selang kepercayaan, penjajaran, dan ringkasan."""
import re, time, torch, numpy as np
from k10_terjemah import tok, mt, terjemah, bleu
from k10_nusax import chrf
import k10_textrank as tr
kal, ringkas_acuan, rouge, skor_tr, XT = tr.kal, tr.acuan, tr.rouge, tr.skor, tr.X


print("\n[1] Kepekaan metrik terhadap satu kata")
A = "harga beras di pasar induk naik lima persen pada awal pekan ini"
for nama, h in [("sama", A), ("sinonim", A.replace("awal", "permulaan")), ("arah terbalik", A.replace("naik", "turun")),
                ("susunan diubah", "pada awal pekan ini harga beras di pasar induk naik lima persen")]:
    print(f"{nama:<15} BLEU={bleu([h], [A])[0]:.3f} chrF={chrf([h], [A]):.3f} ROUGE-1={rouge(h, A, 1):.3f} ROUGE-2={rouge(h, A, 2):.3f}")

print("\n[2] Penjajaran dari cross-attention")
s = "Harga beras naik karena musim kemarau yang panjang."
e = tok([s], return_tensors="pt")
with torch.no_grad():
    o = mt.generate(**e, num_beams=1, max_new_tokens=40)
    q = mt(**e, decoder_input_ids=o[:, :-1], output_attentions=True)
M = torch.stack(q.cross_attentions)[:, 0].mean((0, 1)).numpy()
src, tgt = tok.convert_ids_to_tokens(e.input_ids[0]), tok.convert_ids_to_tokens(o[0, 1:])
for i, t in enumerate(tgt):
    r = M[i, :-2]; j = np.argsort(-r)[:2]
    print(f"{t:<10} <- " + ", ".join(f"{src[k]} {r[k]:.2f}" for k in j))

print("\n[3] Panjang ringkasan dan cara memilih")
def mmr(n, lam=.7):
    S = (XT @ XT.T).toarray(); r = skor_tr / skor_tr.max(); p = []
    while len(p) < n:
        sisa = [i for i in range(len(kal)) if i not in p]
        p.append(max(sisa, key=lambda i: lam*r[i] - (1-lam)*max([S[i, j] for j in p], default=0)))
    return p
def serakah(n):
    p = []
    while len(p) < n:
        sisa = [i for i in range(len(kal)) if i not in p]
        p.append(max(sisa, key=lambda i: rouge(" ".join(kal[j] for j in sorted(p+[i])), ringkas_acuan, 1)))
    return p
gab = lambda p: " ".join(kal[i] for i in sorted(p))
for n in (1, 2, 3, 4, 5, 6):
    print(n, " ".join(f"{nm}={rouge(gab(p), ringkas_acuan, 1):.3f}" for nm, p in
          [("awal", range(n)), ("TextRank", np.argsort(-skor_tr)[:n]), ("MMR", mmr(n)), ("batas-atas", serakah(n))]))
print("MMR memilih", sorted(i+1 for i in mmr(3)), "| batas atas memilih", sorted(i+1 for i in serakah(3)))

print("\n[4] Garis dasar chrF dan selang kepercayaan, 60 ulasan NusaX")
from k10_nusax import D as NX, ids, acuan as AN, terjemah as tj
sumber = [NX["indonesian"][i] for i in ids]; H = {}
for b in (1, 2, 4, 8):
    t0 = time.time(); H[b] = tj(sumber, b); s, bp, _ = bleu(H[b], AN)
    print(f"balok={b} BLEU={s:.3f} chrF={chrf(H[b], AN):.3f} BP={bp:.2f} "
          f"kata={np.mean([len(h.split()) for h in H[b]]):.1f} waktu={time.time()-t0:.0f} dtk")
acak = np.random.default_rng(0)
G = [chrf([H[1][i] for i in acak.permutation(60)], AN) for _ in range(50)]
print(f"chrF dengan acuan tertukar: {np.mean(G):.3f} (terbesar {max(G):.3f})")
S = {b: [] for b in (1, 4)}
for _ in range(1000):
    p = acak.integers(0, 60, 60)
    for b in S: S[b].append(bleu([H[b][i] for i in p], [AN[i] for i in p])[0])
for b in S: print(f"balok={b} selang 95% BLEU", np.percentile(S[b], [2.5, 97.5]).round(3))
d = np.array(S[4]) - S[1]; print("selisih", np.percentile(d, [2.5, 97.5]).round(3), "peluang balok 4 lebih baik", (d > 0).mean())
