"""Bab 15: memperkecil vektor (PCA, int8, biner), penyaringan metadata, dan pembaruan indeks."""
import numpy as np, time
z = np.load("emb_smsa.npz"); X, Q = z["X"].astype("float32"), z["Q"][:500].astype("float32"); n = len(X)
acu = np.argpartition(-(Q @ X.T), 10, 1)[:, :10]
rec = lambda S: np.mean([len(set(a) & set(b)) / 10 for a, b in zip(acu, np.argpartition(-S, 10, 1)[:, :10])])
def ulang(S, m=100):
    c = np.argpartition(-S, m, 1)[:, :m]; h = [k[np.argsort(-(X[k] @ q))[:10]] for q, k in zip(Q, c)]; return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(acu, h)])
print(f"[1] {n} vektor {X.shape[1]} dimensi, FP32 = {X.nbytes/1e6:.1f} MB")
mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2]
for d in (256, 128, 64, 32, 16):
    A, B = (X - mu) @ V[:d].T, (Q - mu) @ V[:d].T; S = -(((B**2).sum(1)[:, None] + (A**2).sum(1)[None]) - 2 * B @ A.T)
    print(f"PCA {d:<4} {n*d*4/1e6:5.1f} MB recall@10={rec(S):.3f} setelah nilai ulang 100 calon={ulang(S):.3f}")
k = 127 / np.abs(X).max(); I = np.round(X * k).astype("int8"); S = Q @ I.T.astype("float32"); print(f"int8     {I.nbytes/1e6:5.1f} MB recall@10={rec(S):.3f} setelah nilai ulang={ulang(S):.3f}")
b = (X > mu); S = -((Q > mu)[:, None, :] != b[None]).sum(-1).astype("float32") if n * 500 * 384 < 0 else (np.where(Q > mu, 1, -1).astype("float32") @ np.where(b, 1, -1).astype("float32").T)
print(f"biner    {n*48/1e6:5.1f} MB recall@10={rec(S):.3f} setelah nilai ulang={ulang(S):.3f}")
print("[2] Menyaring sesudah atau sebelum pencarian"); r = np.random.default_rng(0); S = Q @ X.T
for bagian in (.5, .1, .01):
    boleh = r.random(n) < bagian; c = np.argpartition(-S, 10, 1)[:, :10]; print(f"boleh dibaca={bagian:.0%} saring sesudah: rata-rata tersisa={boleh[c].sum(1).mean():.1f} dari 10, tanpa hasil={np.mean(boleh[c].sum(1)==0):.1%}")
print("[3] Ukuran tumpukan penyandian")
from sentence_transformers import SentenceTransformer
from data_smsa import latih
m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"); T = latih.teks.tolist()[:256]; m.encode(T[:8])
for b in (1, 8, 32, 128): t = time.perf_counter(); m.encode(T, batch_size=b); print(f"tumpukan={b:<4} {256/(time.perf_counter()-t):6.0f} teks per detik")
