import re, time, torch, torch.nn as nn, pandas as pd
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
torch.manual_seed(42)

kolom = ["teks", "label"]
latih = pd.read_csv("../data/smsa_train_preprocess.tsv", sep="\t",
                    header=None, names=kolom)
uji   = pd.read_csv("../data/smsa_valid_preprocess.tsv", sep="\t",
                    header=None, names=kolom)
kelas = ["negative", "neutral", "positive"]
token = lambda s: re.findall(r"\w+", s.lower())

# 1. Kosakata: kata dengan frekuensi >= 2; indeks 0 = <pad>, 1 = <unk>
frek = Counter(w for t in latih.teks for w in token(t))
kamus = {w: i + 2 for i, w in enumerate(w for w, c in frek.items() if c >= 2)}
def ke_tensor(daftar_teks, panjang=64):
    X = torch.zeros(len(daftar_teks), panjang, dtype=torch.long)
    for i, t in enumerate(daftar_teks):
        ids = [kamus.get(w, 1) for w in token(t)][:panjang]
        X[i, :len(ids)] = torch.tensor(ids)
    return X
Xl, Xu = ke_tensor(latih.teks), ke_tensor(uji.teks)
yl = torch.tensor([kelas.index(l) for l in latih.label])

# 2. Model: embedding -> LSTM dua arah -> lapisan linear
class KlasifikasiLSTM(nn.Module):
    def __init__(self, n_kata, d_emb=64, d_hid=64, n_kelas=3):
        super().__init__()
        self.emb = nn.Embedding(n_kata, d_emb, padding_idx=0)
        self.lstm = nn.LSTM(d_emb, d_hid, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * d_hid, n_kelas)
    def forward(self, x):
        h, _ = self.lstm(self.emb(x))                 # (batch, waktu, 2*d_hid)
        topeng = (x != 0).unsqueeze(-1)
        h = (h * topeng).sum(1) / topeng.sum(1).clamp(min=1)  # rata-rata token
        return self.out(h)

model = KlasifikasiLSTM(len(kamus) + 2)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
loss_fn = nn.CrossEntropyLoss()
print("Ukuran kosakata:", len(kamus) + 2,
      "| parameter:", sum(p.numel() for p in model.parameters()))

# 3. Pelatihan
for epoch in range(1, 5):
    model.train(); total = 0.0; t0 = time.time()
    perm = torch.randperm(len(Xl))
    for i in range(0, len(Xl), 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(Xl[idx]), yl[idx])
        loss.backward(); opt.step()
        total += loss.item() * len(idx)
    model.eval()
    with torch.no_grad():
        pred = model(Xu).argmax(1).numpy()
    prediksi = [kelas[p] for p in pred]
    print(f"epoch {epoch}: loss={total/len(Xl):.4f}  "
          f"akurasi uji={accuracy_score(uji.label, prediksi):.3f}  "
          f"F1-makro={f1_score(uji.label, prediksi, average='macro'):.3f}  "
          f"({time.time()-t0:.0f} dtk)")
