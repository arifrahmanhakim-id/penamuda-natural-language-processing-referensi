"""Bab 13: bit kuantisasi dan perplexity, bahasa dan jumlah token, suhu dan keragaman, serta pengulangan."""
import math, time, torch, copy
from collections import Counter
from slm import SLM
torch.set_num_threads(2); s = SLM(); tok, m = s.tok, s.m
ID = ["Pemerintah menaikkan anggaran pendidikan untuk memperbaiki sekolah di daerah terpencil.", "Harga beras naik karena musim kemarau berlangsung lebih lama daripada biasanya.",
      "Mahasiswa wajib mengisi kartu rencana studi sebelum semester baru dimulai.", "Penduduk desa bekerja sama membangun jembatan yang rusak akibat banjir.", "Perpustakaan itu menyimpan ribuan naskah kuno yang ditulis dengan aksara Jawa."]
EN = ["The government raised the education budget to improve schools in remote areas.", "Rice prices rose because the dry season lasted longer than usual.",
      "Students must fill in the study plan card before the new semester begins.", "The villagers worked together to build the bridge damaged by the flood.", "The library keeps thousands of ancient manuscripts written in Javanese script."]
def nll(m, T):
    a = n = 0
    for t in T:
        x = tok(t, return_tensors="pt").input_ids
        with torch.no_grad(): a += m(x, labels=x).loss.item() * (x.shape[1] - 1)
        n += x.shape[1] - 1
    return a, n
print("[1] Bahasa")
for nm, T in (("Indonesia", ID), ("Inggris", EN)):
    a, n = nll(m, T); k = sum(len(t.split()) for t in T); print(f"{nm:<10} kata={k} token={n+len(T)} token per kata={(n+len(T))/k:.2f} perplexity per token={math.exp(a/n):.1f} bit per kata={a/math.log(2)/k:.1f}")
print("[2] Kuantisasi tiruan pada bobot linear")
def kuant(W, bit, grup):
    q = 2**(bit - 1) - 1; w = W.reshape(W.shape[0], -1, grup) if grup and W.shape[1] % grup == 0 else W.unsqueeze(1)
    k = w.abs().amax(-1, keepdim=True) / q; return (torch.round(w / k.clamp(min=1e-9)).clamp(-q - 1, q) * k).reshape(W.shape)
asal = {n: p.data.clone() for n, p in m.named_parameters() if p.dim() == 2 and "embed" not in n}
print(f"asli FP32 perplexity={math.exp(nll(m, ID)[0]/nll(m, ID)[1]):.1f}")
for bit in (8, 6, 4, 3, 2):
    for g in (0, 32):
        e = d = 0
        for n, p in m.named_parameters():
            if n in asal: b = kuant(asal[n], bit, g); e += ((b - asal[n])**2).sum().item(); d += (asal[n]**2).sum().item(); p.data.copy_(b)
        a, n = nll(m, ID); print(f"{bit} bit, {'per 32 bobot' if g else 'per baris':<12} galat relatif={e/d:.2e} perplexity={math.exp(min(a/n, 20)):.1f}", flush=True)
for n, p in m.named_parameters():
    if n in asal: p.data.copy_(asal[n])
print("[3] Suhu dan keragaman (20 jawaban)")
x = s.ids("Sebutkan satu makanan khas Indonesia. Jawab dengan nama makanannya saja.")
for suhu in (.3, .7, 1.0, 1.5):
    torch.manual_seed(0); o = m.generate(x.repeat(20, 1), attention_mask=torch.ones(20, x.shape[1]), do_sample=True, temperature=suhu, top_p=1., top_k=0, max_new_tokens=8, repetition_penalty=1.)
    J = Counter(tok.decode(z[x.shape[1]:], skip_special_tokens=True).strip().strip(".").lower() for z in o); print(f"suhu={suhu} jawaban berbeda={len(J)} tersering={J.most_common(2)}")
print("[4] Hukuman pengulangan")
x = s.ids("Tulis satu paragraf tentang manfaat membaca buku.")
for h in (1.0, 1.1, 1.3):
    o = m.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=90, repetition_penalty=h); t = tok.decode(o[0][x.shape[1]:], skip_special_tokens=True); w = t.lower().split(); g = list(zip(w, w[1:], w[2:]))
    print(f"hukuman={h} trigram berulang={1-len(set(g))/len(g):.1%} | {' '.join(t.split())[:150]}")
