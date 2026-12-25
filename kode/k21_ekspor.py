import os, time, numpy as np, torch, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer
from data_smsa import latih, uji

nama = "indobenchmark/indobert-base-p1"; torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(nama); bert = AutoModel.from_pretrained(nama).eval()
class Sandi(torch.nn.Module):
    def __init__(self): super().__init__(); self.b = bert
    def forward(self, input_ids, attention_mask):
        h = self.b(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1); return (h * m).sum(1) / m.sum(1)
S = Sandi().eval(); e = tok(["halo dunia"], return_tensors="pt")
torch.onnx.export(S, (e.input_ids, e.attention_mask), "sandi.onnx",
    opset_version=14, input_names=["input_ids", "attention_mask"],
    output_names=["v"],
    dynamic_axes={k: {0: "b", 1: "t"} for k in ("input_ids", "attention_mask")})
quantize_dynamic("sandi.onnx", "sandi8.onnx", weight_type=QuantType.QInt8)
o = ort.SessionOptions(); o.intra_op_num_threads = 2
sesi = {f: ort.InferenceSession(f, o, providers=["CPUExecutionProvider"])
        for f in ("sandi.onnx", "sandi8.onnx")}
def lari(jenis, T):
    e = tok(T, padding=True, truncation=True, max_length=64, return_tensors="np")
    x = {k: e[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
    if jenis != "torch": return sesi[jenis].run(None, x)[0]
    with torch.no_grad(): return S(**{k: torch.from_numpy(v) for k, v in x.items()}).numpy()
def semua(jenis, T, b=16):
    T = list(T); u = np.argsort([len(t) for t in T])
    return np.vstack([lari(jenis, [T[j] for j in u[i:i+b]]) for i in range(0, len(T), b)])[np.argsort(u)]
L = latih.sample(1000, random_state=0); U = uji.sample(400, random_state=0)
kepala = LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced").fit(semua("torch", L.teks), L.label)
acuan = kepala.predict(semua("torch", U.teks)); satu = [U.teks.iloc[i] for i in range(60)]
for j, f in (("torch", None), ("sandi.onnx", "sandi.onnx"), ("sandi8.onnx", "sandi8.onnx")):
    p = kepala.predict(semua(j, U.teks)); w = []
    for t in satu:
        t0 = time.perf_counter(); lari(j, [t]); w.append((time.perf_counter()-t0)*1e3)
    mb = os.path.getsize(f)/1e6 if f else sum(x.numel() for x in S.parameters())*4/1e6
    print(f"{j:<12} {mb:5.0f} MB  p50={np.median(w):5.0f} md  p95={np.percentile(w, 95):5.0f} md  "
          f"F1={f1_score(U.label, p, average='macro'):.3f}  sama={np.mean(p == acuan):.1%}", flush=True)
for b in (1, 2, 4, 8, 16, 32):                 # pengaruh ukuran batch
    T = [t for t in U.teks if 15 <= len(t.split()) <= 30][:32]; t0 = time.perf_counter()
    for i in range(0, 32, b): lari("sandi.onnx", T[i:i+b])
    d = time.perf_counter() - t0
    print(f"batch={b:>2}: {32/d:5.1f} teks/dtk, {d/(32/b)*1e3:6.0f} md per batch")
os.remove("sandi.onnx"); os.remove("sandi8.onnx")
