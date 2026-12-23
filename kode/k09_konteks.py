import torch, numpy as np
from transformers import AutoTokenizer, AutoModel
np.set_printoptions(precision=2, suppress=True)

nama = "indobenchmark/indobert-base-p1"
tok = AutoTokenizer.from_pretrained(nama)
bert = AutoModel.from_pretrained(nama, attn_implementation="eager").eval()

def vektor(kalimat, kata):
    e = tok(kalimat, return_tensors="pt")
    with torch.no_grad(): h = bert(**e).last_hidden_state[0]
    i = e.input_ids[0].tolist().index(tok.convert_tokens_to_ids(kata))
    return h[i] / h[i].norm()

K = ["bisa ular itu sangat mematikan",
     "racun dan bisa kobra menyerang saraf",
     "saya bisa datang besok pagi",
     "kami bisa menyelesaikan tugas itu"]
E = torch.stack([vektor(k, "bisa") for k in K])
print("Kemiripan kata 'bisa' antar-kalimat:\n", (E @ E.T).numpy())

# Menghitung parameter
c = bert.config; d, L, V = c.hidden_size, c.num_hidden_layers, c.vocab_size
emb = (V + c.max_position_embeddings + c.type_vocab_size) * d + 2*d
att = 4 * (d*d + d)
ffn = d*c.intermediate_size + c.intermediate_size \
      + c.intermediate_size*d + d
print(f"V={V} d={d} L={L} h={c.num_attention_heads}")
print(f"embedding={emb:,} | per blok: attention={att:,} "
      f"ffn={ffn:,} norma={4*d:,}")
total = emb + L * (att + ffn + 4*d) + (d*d + d)
print(f"rumus={total:,} | model={sum(p.numel() for p in bert.parameters()):,}")

# Bobot attention
s = "kucing itu tidur karena dia lelah"
e = tok(s, return_tensors="pt")
with torch.no_grad(): A = bert(**e, output_attentions=True).attentions
t = tok.convert_ids_to_tokens(e.input_ids[0])
i, j = t.index("dia"), t.index("kucing")
skor = [(A[l][0, h, i, j].item(), l+1, h+1)
        for l in range(L) for h in range(12)]
w, l, h = max(skor)
print(f"dia->kucing terkuat: lapisan {l}, kepala {h}, bobot {w:.2f}")
print(t); print(A[l-1][0, h-1].numpy())
