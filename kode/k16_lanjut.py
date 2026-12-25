"""Bab 16: waktu token pertama menurut panjang konteks dan pemeriksa angka sebelum jawaban ditampilkan."""
import re, time, torch, numpy as np
from rag_sederhana import SistemRAG, Retriever, Generator, baca_kalimat
from data_uji import UJI, TAK_TERJAWAB, benar
torch.set_num_threads(2); S = SistemRAG(Retriever(baca_kalimat("../data/panduan_akademik_fiktif.txt")), Generator())
tok, m = S.generator.tok, S.generator.model
print("[1] Membaca dan menulis")
x = tok(open("../data/panduan_akademik_fiktif.txt").read(), return_tensors="pt").input_ids
for n in (64, 128, 256, 512, 1024):
    a = []
    with torch.no_grad():
        for _ in range(3): t = time.perf_counter(); o = m(x[:, :n], use_cache=True); a.append(time.perf_counter() - t)
        t = time.perf_counter(); p, z = o.past_key_values, o.logits[:, -1:].argmax(-1)
        for _ in range(20): o = m(z, past_key_values=p, use_cache=True); p, z = o.past_key_values, o.logits[:, -1:].argmax(-1)
    print(f"konteks={n:<5} token pertama={np.median(a):.2f} dtk, token berikutnya={(time.perf_counter()-t)/20*1000:.0f} ms", flush=True)
print("[2] Pemeriksa angka")
KATA = dict(satu="1", dua="2", tiga="3", empat="4", lima="5", enam="6",
            tujuh="7", delapan="8", sembilan="9", sepuluh="10")
def angka(t):
    huruf = {v for k, v in KATA.items() if re.search(rf"\b{k}\b", t.lower())}
    return set(re.findall(r"\d+(?:[.,]\d+)*", t)) | huruf
H = []
for q, _, f in UJI + [(q, None, None) for q in TAK_TERJAWAB]:
    j, k = S.tanya(q); k = " ".join(c["teks"] for c in k); H.append((q, j, bool(f) and benar(j, f), angka(j) <= angka(k), bool(angka(j) - angka(q))))
    print(f"{'benar' if H[-1][2] else 'salah'} {'lolos  ' if H[-1][3] else 'ditahan'} {q[:46]:<46} {' '.join(j.split())[:70]}", flush=True)
b, l = np.array([h[2] for h in H]), np.array([h[3] for h in H]); print(f"tanpa pemeriksa: benar {b.sum()} dari {len(b)} | dengan pemeriksa: ditampilkan {l.sum()}, benar {(b&l).sum()}, salah ditahan {(~b&~l).sum()}, benar ikut ditahan {(b&~l).sum()}")
