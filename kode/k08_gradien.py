import random, torch
from collections import Counter, defaultdict
from data_smsa import latih

# 1. Pengaruh masukan pertama terhadap keadaan terakhir
torch.manual_seed(0)
def pengaruh(jenis, T, n=20):
    s = 0
    for _ in range(n):
        r = getattr(torch.nn, jenis)(16, 32)
        if jenis == "LSTM":                    # bias gerbang lupa = 1
            with torch.no_grad(): r.bias_ih_l0[32:64] = 1
        x = torch.randn(T, 1, 16, requires_grad=True)
        r(x)[0][-1].sum().backward(); s += x.grad[0].norm().item()
    return s / n
for j in ("RNN", "GRU", "LSTM"):
    print(f"{j:<5}", " ".join(f"T={T}:{pengaruh(j, T):.1e}"
                                 for T in (2, 5, 10, 20, 50)))

# 2. Membangkitkan teks dari hitungan n-gram
def bangkit(n, acak, maks=14):
    H = defaultdict(Counter)
    for t in latih.teks:
        k = ["<s>"]*(n-1) + t.split() + ["</s>"]
        for i in range(n-1, len(k)): H[tuple(k[i-n+1:i])][k[i]] += 1
    k = ["<s>"]*(n-1)
    while len(k) < maks + n:
        c = H[tuple(k[len(k)-n+1:])]
        w = acak.choices(list(c), list(c.values()))[0]
        if w == "</s>": break
        k.append(w)
    return " ".join(k[n-1:]), sum(len(c) == 1 for c in H.values()) / len(H)
for n in (1, 2, 3, 4):
    t, satu = bangkit(n, random.Random(3))
    print(f"n={n} (riwayat dengan satu lanjutan: {satu:.0%})\n   {t}")
