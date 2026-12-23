import io, math, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

nama = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(nama)
muat = lambda: AutoModelForCausalLM.from_pretrained(
    nama, torch_dtype=torch.float32).eval()
isi = open("../data/panduan_akademik_fiktif.txt", encoding="utf-8").read()
ids = tok(isi, return_tensors="pt").input_ids[:, :1024]
tanya = tok.apply_chat_template([{"role": "user", "content":
    "Jelaskan manfaat membaca buku."}], add_generation_prompt=True,
    return_tensors="pt")

def ukur(label, m):
    with torch.no_grad():
        loss = m(ids, labels=ids).loss.item()
        hasil = {}
        for cache in (True, False):
            t0 = time.time()
            o = m.generate(tanya, attention_mask=torch.ones_like(tanya),
                max_new_tokens=40, min_new_tokens=40, do_sample=False,
                use_cache=cache)
            hasil[cache] = 40 / (time.time() - t0)
    b = io.BytesIO(); torch.save(m.state_dict(), b)
    print(f"{label:<6} ukuran={b.tell()/1e9:.2f} GB  "
          f"perplexity={math.exp(loss):.2f}  "
          f"token/dtk: cache={hasil[True]:.1f}, "
          f"tanpa cache={hasil[False]:.1f}", flush=True)
    print("  ", tok.decode(o[0, tanya.shape[1]:],
                           skip_special_tokens=True)[:150])

m = muat(); c = m.config; print("token uji:", ids.shape[1])
print("lapisan", c.num_hidden_layers, "| kepala", c.num_attention_heads,
      "| kepala KV", c.num_key_value_heads, "| d", c.hidden_size)
ukur("FP32", m)
torch.backends.quantized.engine = "fbgemm"
q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear},
                                           dtype=torch.qint8)
ukur("INT8", q)
