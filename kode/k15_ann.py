import os, subprocess, sys, time, numpy as np, faiss

faiss.omp_set_num_threads(1)
if not os.path.exists("emb_smsa.npz"):
    subprocess.run([sys.executable, "k15_sandi.py"], check=True)
d = np.load("emb_smsa.npz"); X, Q = d["X"], d["Q"][:500]
n, dim = X.shape; print("Basis:", X.shape, "| kueri:", len(Q))

datar = faiss.IndexFlatIP(dim); datar.add(X)
_, benar = datar.search(Q, 10)

def ukur(nama, ix):
    t0 = time.perf_counter()          # satu kueri setiap kali
    I = [ix.search(q[None], 10)[1][0] for q in Q]
    t = (time.perf_counter() - t0) / len(Q) * 1e3
    r = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, benar)])
    mb = len(faiss.serialize_index(ix)) / 1e6
    print(f"{nama:<20} recall@10={r:.3f}  {t:.3f} ms  {mb:5.1f} MB")

ukur("Datar", datar)
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, 100,
                         faiss.METRIC_INNER_PRODUCT)
ivf.train(X); ivf.add(X)
for p in (1, 5, 10, 20):
    ivf.nprobe = p; ukur(f"IVF100 nprobe={p}", ivf)
h = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
h.hnsw.efConstruction = 200; h.add(X)
for ef in (16, 64, 128):
    h.hnsw.efSearch = ef; ukur(f"HNSW32 ef={ef}", h)
for M in (16, 48, 96):
    pq = faiss.IndexPQ(dim, M, 8, faiss.METRIC_INNER_PRODUCT)
    pq.train(X); pq.add(X); ukur(f"PQ M={M}", pq)
