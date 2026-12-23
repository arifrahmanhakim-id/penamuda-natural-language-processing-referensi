import torch

# Tiga jawaban untuk satu prompt; acuan = model sebelum diselaraskan
torch.manual_seed(0)
nama = ["sopan & benar", "panjang & kosong", "kasar"]
acuan = torch.tensor([1.0, 1.5, 0.5]).log_softmax(0)
pasangan = [(0, 1), (0, 2), (1, 2)]               # (dipilih, ditolak)
print("awal     ", [f"{p:.3f}" for p in acuan.exp()])
for beta in (0.1, 0.5, 2.0):
    z = acuan.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(300):
        lp = z.log_softmax(0); r = lp - acuan     # rasio log terhadap acuan
        rugi = -sum(torch.nn.functional.logsigmoid(beta * (r[w] - r[l]))
                    for w, l in pasangan) / len(pasangan)
        opt.zero_grad(); rugi.backward(); opt.step()
    lp = z.log_softmax(0).detach(); kl = (lp.exp() * (lp - acuan)).sum()
    print(f"beta={beta:<4}", [f"{p:.3f}" for p in lp.exp()],
          f"rugi={rugi.item():.3f} KL={kl:.3f}")
s = lambda x: torch.sigmoid(torch.tensor(x)).item()
print("Bradley-Terry: r=2,0 lawan 0,5 ->", round(s(1.5), 3))
