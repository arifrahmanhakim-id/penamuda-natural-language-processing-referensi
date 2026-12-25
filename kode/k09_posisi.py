import torch, numpy as np
from transformers import AutoModel, AutoTokenizer

# 1. Penyandian posisi sinusoida
def posisi(T, d):
    p = np.arange(T)[:, None]; w = 10000 ** (-np.arange(0, d, 2) / d)
    P = np.zeros((T, d)); P[:, 0::2], P[:, 1::2] = np.sin(p*w), np.cos(p*w)
    return P
print(posisi(3, 4).round(3))
P = posisi(100, 384); P /= np.linalg.norm(P, axis=1, keepdims=True)
print("kosinus posisi 20 dengan 20,21,25,40,80:",
      (P[20] @ P[[20, 21, 25, 40, 80]].T).round(3))

# 2. Tanpa posisi, attention tidak mengenal urutan
torch.manual_seed(0)
lapis = torch.nn.TransformerEncoderLayer(16, 2, 32, dropout=0,
                                         batch_first=True).eval()
x = torch.randn(1, 5, 16); acak = torch.tensor([3, 0, 4, 1, 2])
a, b = lapis(x)[:, acak], lapis(x[:, acak])
print("selisih terbesar setelah pengacakan:", f"{(a - b).abs().max().item():.1e}")
Q = torch.tensor(posisi(5, 16), dtype=torch.float32)
a, b = lapis(x + Q)[:, acak], lapis(x[:, acak] + Q)
print("dengan posisi:", f"{(a - b).abs().max().item():.2f}")

# 3. Ke mana 124 juta parameter IndoBERT pergi?
nama = "indobenchmark/indobert-base-p1"
m = AutoModel.from_pretrained(nama); G = {}
for n, p in m.named_parameters():
    k = ("embedding" if n.startswith("emb") else "attention" if "attention" in n
         else "umpan maju" if "encoder" in n else "pooler")
    G[k] = G.get(k, 0) + p.numel()
total = sum(G.values())
for k, v in G.items(): print(f"{k:<11}{v:>12,}  {v/total:.1%}")
print(f"{'jumlah':<11}{total:>12,}")

# 4. Seberapa peka IndoBERT terhadap urutan kata?
tok = AutoTokenizer.from_pretrained(nama); m.eval()
def v(t):
    e = tok(t, return_tensors="pt")
    with torch.no_grad(): return m(**e).last_hidden_state[0, 1:-1].mean(0)
kos = lambda a, b: torch.cosine_similarity(v(a), v(b), 0).item()
s = "anjing itu mengejar kucing"
for t in ("kucing itu mengejar anjing", "anjing itu memburu kucing",
          "harga saham turun tajam"): print(f"{kos(s, t):.3f}  {t}")
