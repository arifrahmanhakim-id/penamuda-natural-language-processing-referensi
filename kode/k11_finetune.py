import sys, time, torch, torch.nn as nn, numpy as np
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification)
from sklearn.metrics import accuracy_score, f1_score
from data_smsa import latih, uji

class LoRA(nn.Module):
    """Lapisan linear beku ditambah koreksi berperingkat rendah."""
    def __init__(self, asal, r=8, alpha=16):
        super().__init__()
        self.asal, self.skala = asal, alpha / r
        self.A = nn.Parameter(torch.randn(r, asal.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(asal.out_features, r))
    def forward(self, x):
        return self.asal(x) + (x @ self.A.T @ self.B.T) * self.skala

def buat(cara):
    m = AutoModelForSequenceClassification.from_pretrained(
        "indobenchmark/indobert-base-p1", num_labels=3)
    if cara != "penuh":
        for p in m.bert.parameters(): p.requires_grad = False
    if cara == "lora":
        for l in m.bert.encoder.layer:
            s = l.attention.self
            s.query, s.value = LoRA(s.query), LoRA(s.value)
    return m

def jalankan(cara, n, epoch=2, b=16):
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
    kelas = ["negative", "neutral", "positive"]
    d = latih.sample(n, random_state=0)
    enk = lambda t: tok(list(t), padding=True, truncation=True,
                        max_length=64, return_tensors="pt")
    T, y = d.teks.tolist(), torch.tensor([kelas.index(l) for l in d.label])
    m = buat(cara)
    P = [p for p in m.parameters() if p.requires_grad]
    lr = {"penuh": 3e-5, "lora": 1e-3, "kepala": 1e-3}[cara]
    opt = torch.optim.AdamW(P, lr=lr)
    langkah, t0 = epoch * (n // b), time.time()
    jad = torch.optim.lr_scheduler.LambdaLR(opt, lambda s:
        min((s + 1) / (0.1 * langkah), (langkah - s) / (0.9 * langkah)))
    for e in range(epoch):
        m.train(); total = 0
        for i in torch.randperm(n)[:n // b * b].view(-1, b):
            out = m(**enk([T[j] for j in i]), labels=y[i])
            out.loss.backward()
            nn.utils.clip_grad_norm_(P, 1.0)
            opt.step(); jad.step(); opt.zero_grad()
            total += out.loss.item()
        m.eval(); h = []
        with torch.no_grad():
            for i in range(0, len(uji), 64):
                h += m(**enk(uji.teks[i:i+64])).logits.argmax(1).tolist()
        p = [kelas[i] for i in h]
        print(f"{cara:<6} n={n:<5} epoch {e+1} "
              f"loss={total/(n//b):.3f} "
              f"akurasi={accuracy_score(uji.label, p):.3f} "
              f"F1={f1_score(uji.label, p, average='macro'):.3f} "
              f"({(time.time()-t0)/60:.1f} mnt)", flush=True)
    print(f"  parameter dilatih: {sum(p.numel() for p in P):,}",
          flush=True)

if __name__ == "__main__":
    for cara, n in [("kepala", 2000), ("lora", 2000), ("penuh", 500),
                    ("penuh", 2000)]:
        jalankan(cara, n)
