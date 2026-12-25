import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

nama = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(nama)
model = AutoModelForCausalLM.from_pretrained(
    nama, torch_dtype=torch.float32).eval()

n_param = sum(p.numel() for p in model.parameters())
print(f"Parameter: {n_param:,} | ukuran kosakata: {len(tok):,} | "
      f"konteks maks: {model.config.max_position_embeddings:,} token")
for nama_presisi, bita in [("FP32", 4), ("FP16", 2), ("INT8", 1), ("INT4", 0.5)]:
    print(f"  bobot {nama_presisi}: {n_param * bita / 1e9:.2f} GB")

def bangkitkan(pertanyaan, **opsi):
    pesan = [{"role": "user", "content": pertanyaan}]
    ids = tok.apply_chat_template(pesan, add_generation_prompt=True,
                                  return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), **opsi)
    baru = out[0][ids.shape[1]:]
    laju = len(baru) / (time.time() - t0)
    return tok.decode(baru, skip_special_tokens=True).strip(), laju

# 1. Dekode greedy tanpa konteks dokumen
jawaban, kecepatan = bangkitkan(
    "Berapa batas maksimal kemiripan naskah skripsi?",
    max_new_tokens=60, do_sample=False, repetition_penalty=1.1)
print(f"\n[greedy, {kecepatan:.1f} token/dtk]\n{jawaban}")

# 2. Sampling dengan temperatur berbeda
for T in (0.2, 1.2):
    for benih in (0, 1):
        torch.manual_seed(benih)
        teks, _ = bangkitkan(
            "Lanjutkan kalimat ini dengan satu kalimat: Pagi ini di kampus,",
            max_new_tokens=30, do_sample=True, temperature=T, top_p=0.9)
        print(f"T={T} benih={benih}: {teks}")
