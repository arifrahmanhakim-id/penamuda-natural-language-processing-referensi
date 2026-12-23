import time, torch, numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from data_smsa import latih, uji

nama = "indobenchmark/indobert-base-p1"
tok = AutoTokenizer.from_pretrained(nama)
bert = AutoModel.from_pretrained(nama).eval()

def sandi(teks, b=32):
    """Rata-rata keadaan tersembunyi dan vektor [CLS]."""
    urut = np.argsort([len(t) for t in teks]); R, C = [], []
    for i in range(0, len(teks), b):
        e = tok([teks[j] for j in urut[i:i+b]], padding=True,
                truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad(): h = bert(**e).last_hidden_state
        m = e.attention_mask.unsqueeze(-1)
        R.append((h * m).sum(1) / m.sum(1)); C.append(h[:, 0])
    balik = np.argsort(urut)
    return [torch.cat(x).numpy()[balik] for x in (R, C)]

t0 = time.time()
kecil = latih.sample(2000, random_state=0)
A, B = sandi(kecil.teks.tolist()), sandi(uji.teks.tolist())
print(f"Penyandian 3.260 ulasan: {time.time()-t0:.0f} dtk")
for n, X, Z in zip(["Rata-rata token", "Vektor [CLS]"], A, B):
    m = LogisticRegression(max_iter=3000, C=0.1,
                           class_weight="balanced")
    p = m.fit(X, kecil.label).predict(Z)
    print(f"{n:<16} akurasi={accuracy_score(uji.label, p):.3f}  "
          f"F1-makro={f1_score(uji.label, p, average='macro'):.3f}")
