"""Bab 9: penskalaan attention, biaya panjang kalimat, kestabilan Word2Vec, dan sebaran arah embedding."""
import time, numpy as np, torch, re, random
from data_smsa import latih, uji
torch.manual_seed(0); r = np.random.default_rng(0)
print("[1] Penskalaan hasil kali titik (10 kunci acak)")
for d in (4, 64, 512, 4096):
    q, K = r.standard_normal((2000, 1, d)), r.standard_normal((2000, 10, d)) if d < 4096 else r.standard_normal((2000, 10, d)); s = (q * K).sum(-1)
    m = lambda z: np.mean((np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)).max(1))
    print(f"d={d:<5} simpangan={s.std():6.2f}  bobot terbesar tanpa skala={m(s):.3f} dengan skala={m(s/np.sqrt(d)):.3f}")
print("[2] Waktu satu lapis menurut panjang")
torch.set_num_threads(2); L = torch.nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True).eval()
for n in (128, 256, 512, 1024, 2048):
    x = torch.randn(1, n, 256); w = []
    with torch.no_grad():
        for _ in range(6): t = time.perf_counter(); L(x); w.append(time.perf_counter() - t)
    print(f"n={n:<5} {np.median(w)*1000:7.1f} ms  matriks attention={4*n*n*4/1e6:.1f} MB")
print("[3] Kestabilan tetangga Word2Vec antarbenih")
from gensim.models import Word2Vec
D = [re.findall(r"[a-z]+", t.lower()) for t in latih.teks]
for dim, jen in ((25, 5), (100, 5), (100, 2), (100, 10)):
    M = [Word2Vec(D, vector_size=dim, window=jen, min_count=5, sg=1, epochs=8, seed=s, workers=1) for s in (1, 2)]
    K = [w for w in M[0].wv.index_to_key[50:550]]; N = [[{a for a, _ in m.wv.most_similar(w, topn=10)} for w in K] for m in M]
    print(f"dimensi={dim:<4} jendela={jen:<3} tetangga sama={np.mean([len(a & b)/10 for a, b in zip(*N)]):.2f}  harga: {[a for a, _ in M[0].wv.most_similar('harga', topn=5)]}")
print("[4] Kosinus pasangan acak")
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
T = uji.teks.tolist()[:300]; tok = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1"); b = AutoModel.from_pretrained("indobenchmark/indobert-base-p1").eval(); E = []
for i in range(0, 300, 30):
    e = tok(T[i:i+30], padding=True, truncation=True, max_length=48, return_tensors="pt")
    with torch.no_grad(): h = b(**e).last_hidden_state
    a = e.attention_mask[..., None]; E.append(((h * a).sum(1) / a.sum(1)).numpy())
E = np.vstack(E); S = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").encode(T)
for nm, X in (("IndoBERT rata-rata", E), ("IndoBERT dipusatkan", E - E.mean(0)), ("Model kalimat", S)):
    X = X / np.linalg.norm(X, axis=1, keepdims=True); c = (X @ X.T)[np.triu_indices(300, 1)]; print(f"{nm:<20} rata-rata={c.mean():.3f} simpangan={c.std():.3f}")
