"""Bab 18: jumlah calon yang dinilai ulang, waktu, dan pertanyaan yang diparafrase."""
import time, numpy as np, io, contextlib
from sentence_transformers import CrossEncoder
from data_uji import UJI
with contextlib.redirect_stdout(io.StringIO()): import k14_lanjut as g
ce = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"); U = g.U
def mrr(P, teks): 
    r = [next((i for i, j in enumerate(p, 1) if b.lower() in teks[j].lower()), 0) for p, (_, b, _) in zip(P, U)]; return np.mean([x == 1 for x in r]), np.mean([1 / x if x else 0 for x in r])
for nm, Q in (("asli", g.asli), ("parafrase", g.ganti)):
    t, B, D = g.skor(Q, 800); S = g.rrf(B, D); P = np.argsort(-S, 1, kind="stable"); a, b = mrr(P[:, :50], t); print(f"{nm:<10} tanpa nilai ulang      Hit@1={a:.2f} MRR={b:.3f}")
    for k in (3, 5, 10, 25, 50):
        w = time.perf_counter(); H = []
        for q, p in zip(Q, P): s = ce.predict([(q, t[j]) for j in p[:k]]); H.append(p[:k][np.argsort(-s)])
        a, b = mrr(H, t); print(f"{nm:<10} nilai ulang {k:<3} calon  Hit@1={a:.2f} MRR={b:.3f} {(time.perf_counter()-w)/20*1000:5.0f} ms per pertanyaan", flush=True)
