import time, torch
from slm import SLM

besar, kecil = SLM("Qwen/Qwen2.5-1.5B-Instruct"), SLM()
for s in (besar, kecil): s.m.generation_config.repetition_penalty = 1.0  # bawaan Qwen 1,1
P = ["Jelaskan secara singkat mengapa daun berwarna hijau.",
     "Sebutkan tiga manfaat membaca buku.",
     "Ceritakan suasana pagi di pasar tradisional."]

@torch.no_grad()
def biasa(x, n):
    o = besar.m.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                         max_new_tokens=n, min_new_tokens=n)
    return o[0]

@torch.no_grad()
def spekulatif(x, n, g):
    """Model kecil mengusulkan g token, model besar memeriksa sekaligus."""
    awal, usul, terima, panggil = x.shape[1], 0, 0, 0
    while x.shape[1] < awal + n:
        y = kecil.m.generate(x, attention_mask=torch.ones_like(x),
                             do_sample=False, max_new_tokens=g, min_new_tokens=g)
        z = besar.m(y).logits[0, x.shape[1]-1:].argmax(-1); panggil += 1
        d = y[0, x.shape[1]:]; k = 0
        while k < g and d[k] == z[k]: k += 1
        x = torch.cat([x, d[None, :k], z[None, k:k+1]], 1)
        usul += g; terima += k
    return x[0], terima / usul, panggil

n = 40
for t in P:
    x = besar.ids(t); a = biasa(x, n)
    for g in (2, 4):
        b, r, c = spekulatif(x, n, g)
        sama = torch.equal(a[:x.shape[1]+n], b[:x.shape[1]+n])
        print(f"g={g} diterima={r:.0%} panggilan model besar={c} (biasa {n}) "
              f"keluaran sama={sama}", flush=True)
