"""Bab 11: lapisan IndoBERT, jumlah label, pemilihan contoh, lupa, dan peringkat LoRA."""
import numpy as np, torch, time, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from data_smsa import latih, uji
from data_nusax import baca_nusax
warnings.filterwarnings("ignore"); torch.manual_seed(0)
f1 = lambda a, b: f1_score(a, b, average="macro")

print("[1] Lapisan mana yang paling berguna")
from transformers import AutoTokenizer, AutoModel
nama = "indobenchmark/indobert-base-p1"; tok = AutoTokenizer.from_pretrained(nama)
bert = AutoModel.from_pretrained(nama).eval()
def semua_lapisan(teks, b=32):
    urut = np.argsort([len(t) for t in teks]); R = []
    for i in range(0, len(teks), b):
        e = tok([teks[j] for j in urut[i:i+b]], padding=True, truncation=True, max_length=48, return_tensors="pt")
        with torch.no_grad(): h = torch.stack(bert(**e, output_hidden_states=True).hidden_states)
        m = e.attention_mask[None, :, :, None]; R.append((h * m).sum(2) / m.sum(2))
    return torch.cat(R, 1).numpy()[:, np.argsort(urut)]
a = latih.sample(800, random_state=1); A, B = semua_lapisan(a.teks.tolist()), semua_lapisan(uji.teks.tolist()[:600])
for l in range(13):
    m = LogisticRegression(max_iter=3000, C=.1, class_weight="balanced").fit(A[l], a.label)
    print(f"lapisan {l:>2}  F1={f1(uji.label[:600], m.predict(B[l])):.3f}")

print("\n[2] Jumlah label, rata-rata lima pengambilan")
z = np.load("emb_smsa.npz"); X, Q = z["X"], z["Q"]; Y, U = latih.label.values, uji.label.values
for n in (50, 100, 250, 500, 1000, 2000, 5000):
    e, t = [], []
    for s in range(5):
        i = np.random.default_rng(s).permutation(len(Y))[:n]
        e.append(f1(U, LogisticRegression(max_iter=2000, C=10, class_weight="balanced").fit(X[i], Y[i]).predict(Q)))
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); T = v.fit_transform(latih.teks.values[i])
        t.append(f1(U, LinearSVC(class_weight="balanced").fit(T, Y[i]).predict(v.transform(uji.teks))))
    print(f"n={n:>4}  embedding={np.mean(e):.3f}±{np.std(e):.3f}  TF-IDF={np.mean(t):.3f}±{np.std(t):.3f}")

print("\n[3] Memilih contoh yang diberi label")
lr = lambda i: LogisticRegression(max_iter=2000, C=10, class_weight="balanced").fit(X[i], Y[i])
H = {"acak": [], "paling ragu": []}
for s in range(5):
    awal = list(np.random.default_rng(s).permutation(len(Y)))
    for cara in H:
        i, skor = awal[:50], []
        while True:
            m = lr(i); skor.append(f1(U, m.predict(Q)))
            if len(i) >= 450: break
            sisa = np.setdiff1d(np.arange(len(Y)), i)
            if cara == "acak": i = awal[:len(i) + 50]
            else:
                p = np.sort(m.predict_proba(X[sisa]), 1); i = i + list(sisa[np.argsort(p[:, -1] - p[:, -2])[:50]])
        H[cara].append(skor)
for c in H: print(f"{c:<12}", np.mean(H[c], 0).round(3))

print("\n[4] Lupa setelah disesuaikan")
enc = np.load("emb_smsa.npz")
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
jw = {b: baca_nusax("javanese", b) for b in ("train", "test")}; J = {b: st.encode(d.text.tolist(), normalize_embeddings=True) for b, d in jw.items()}
L = ["negative", "neutral", "positive"]; k = lambda y: torch.tensor([L.index(a) for a in y])
def latih_mlp(m, X, y, lr, putaran):
    o = torch.optim.AdamW(m.parameters(), lr=lr); X = torch.tensor(X)
    for _ in range(putaran):
        for i in torch.randperm(len(X)).split(64):
            o.zero_grad(); torch.nn.functional.cross_entropy(m(X[i]), y[i]).backward(); o.step()
    return m
skor = lambda m, X, y: f1(k(y), m(torch.tensor(X)).argmax(1))
baru = lambda: torch.nn.Sequential(torch.nn.Linear(384, 128), torch.nn.ReLU(), torch.nn.Linear(128, 3))
dasar = latih_mlp(baru(), X, k(Y), 1e-3, 5); sd = {a: b.clone() for a, b in dasar.state_dict().items()}
print(f"sebelum          Indonesia={skor(dasar, Q, U):.3f} Jawa={skor(dasar, J['test'], jw['test'].label):.3f}")
for laju in (1e-5, 1e-4, 1e-3, 1e-2):
    m = baru(); m.load_state_dict(sd); latih_mlp(m, J["train"], k(jw["train"].label), laju, 20)
    print(f"laju {laju:<11.0e} Indonesia={skor(m, Q, U):.3f} Jawa={skor(m, J['test'], jw['test'].label):.3f}")
pilih = np.random.default_rng(0).permutation(len(Y))[:500]; m = baru(); m.load_state_dict(sd)
latih_mlp(m, np.vstack([J["train"], X[pilih]]), torch.cat([k(jw["train"].label), k(Y[pilih])]), 1e-3, 20)
print(f"dicampur 500 lama Indonesia={skor(m, Q, U):.3f} Jawa={skor(m, J['test'], jw['test'].label):.3f}")

print("\n[5] Peringkat koreksi")
class LoRA(torch.nn.Module):
    def __init__(s, l, r):
        super().__init__(); s.l = l.requires_grad_(False)
        s.A = torch.nn.Parameter(torch.randn(r, l.in_features) * .02); s.B = torch.nn.Parameter(torch.zeros(l.out_features, r))
    def forward(s, x): return s.l(x) + x @ s.A.T @ s.B.T
for r in (1, 2, 4, 8, 16):
    m = baru(); m.load_state_dict(sd); m[0] = LoRA(m[0], r); m[2] = LoRA(m[2], min(r, 3))
    P = [p for p in m.parameters() if p.requires_grad]; latih_mlp(m, J["train"], k(jw["train"].label), 3e-3, 20)
    print(f"r={r:>2}  parameter={sum(p.numel() for p in P):>5}  Jawa={skor(m, J['test'], jw['test'].label):.3f} Indonesia={skor(m, Q, U):.3f}")
print("parameter penuh", sum(p.numel() for p in baru().parameters()))
