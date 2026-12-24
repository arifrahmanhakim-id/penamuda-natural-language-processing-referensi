"""Bab 8: jumlah data, potongan Kneser-Ney, kosakata, kejutan tiap kata, dan model bahasa LSTM."""
import math, time, torch, contextlib, io
from collections import Counter
with contextlib.redirect_stdout(io.StringIO()): import k08_ngram as g
from data_smsa import latih, uji

def bangun(teks, V, d=.75):
    H, R, U = Counter(), Counter(), Counter()
    for t in teks:
        k = ["<s>"] + [w if w in V else "<unk>" for w in g.tok(t)] + ["</s>"]
        for a, w in zip(k, k[1:]): H[a, w] += 1; R[a] += 1; U[w] += 1
    lanjut, jenis = Counter(w for _, w in H), Counter(a for a, _ in H)
    def p(a, w):
        pk = (lanjut[w] + .1) / (len(H) + .1 * len(V))
        return max(H[a, w] - d, 0) / R[a] + d * jenis[a] / R[a] * pk if R[a] else pk
    return p
def pp(p, V, teks):
    s = n = u = 0
    for t in teks:
        k = ["<s>"] + [w if w in V else "<unk>" for w in g.tok(t)] + ["</s>"]
        for a, w in zip(k, k[1:]): s -= math.log(p(a, w)); n += 1; u += w == "<unk>"
    return math.exp(s / n), u / n

print("[1] Jumlah ulasan latih")
for n in (500, 1000, 2000, 5000, 11000): print(f"n={n:<6} perplexity={pp(bangun(latih.teks[:n], g.V), g.V, uji.teks)[0]:.1f}")
print("[2] Potongan d")
for d in (.1, .3, .5, .75, .9): print(f"d={d:<5} perplexity={pp(bangun(latih.teks, g.V, d), g.V, uji.teks)[0]:.1f}")
print("[3] Batas frekuensi kosakata")
for b in (1, 2, 5, 20, 100):
    V = {w for w, c in g.frek.items() if c >= b} | {"<unk>", "</s>"}; a, u = pp(bangun(latih.teks, V), V, uji.teks); print(f"c>={b:<4} kosakata={len(V):>6} tak dikenal={u:.1%} perplexity={a:.1f}")
print("[4] Kejutan setiap kata (bit)")
p = bangun(latih.teks, g.V)
for t in ("makanan nya enak sekali", "makanan nya enak parkir", "sekali enak nya makanan"):
    k = ["<s>"] + t.split() + ["</s>"]; b = [-math.log2(p(a, w)) for a, w in zip(k, k[1:])]
    print(f"{t}: {[round(x, 1) for x in b]} rata-rata={sum(b)/len(b):.2f} perplexity={2**(sum(b)/len(b)):.1f}")
print("[5] Model bahasa LSTM")
torch.manual_seed(0); torch.set_num_threads(2)
kam = {w: i for i, w in enumerate(["<s>"] + sorted(g.V))}
alir = lambda T: torch.tensor([kam[w if w in kam else "<unk>"] for t in T for w in g.tok(t) + ["</s>"]])
A, B = alir(latih.teks), alir(uji.teks)
class LM(torch.nn.Module):
    def __init__(s, n=192):
        super().__init__(); s.e = torch.nn.Embedding(len(kam), n); s.r = torch.nn.LSTM(n, n, batch_first=True); s.d = torch.nn.Dropout(.4); s.o = torch.nn.Linear(n, len(kam)); s.o.weight = s.e.weight
    def forward(s, x, h=None): y, h = s.r(s.d(s.e(x)), h); return s.o(s.d(y)), h
m = LM(); o = torch.optim.Adam(m.parameters(), 3e-3); ce = torch.nn.functional.cross_entropy
def petak(X, b): n = (len(X) - 1) // b; return X[:n*b].view(b, n), X[1:n*b+1].view(b, n)
x, y = petak(A, 32); a, b = petak(B, 1)
print("parameter", sum(q.numel() for q in m.parameters()), "token latih", len(A), "token uji", len(B))
for e in range(1, 7):
    m.train(); h = None; t0 = time.time()
    for i in range(0, x.shape[1], 32):
        z, h = m(x[:, i:i+32], h); h = tuple(q.detach() for q in h)
        l = ce(z.reshape(-1, len(kam)), y[:, i:i+32].reshape(-1)); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1); o.step()
    m.eval()
    with torch.no_grad(): l = ce(m(a)[0][0], b[0]).item()
    print(f"putaran {e} perplexity uji={math.exp(l):.1f} ({time.time()-t0:.0f} dtk)", flush=True)
