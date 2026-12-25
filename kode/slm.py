"""Pembungkus kecil untuk menilai pilihan dan membangkitkan teks dengan SLM."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class SLM:
    def __init__(self, nama="Qwen/Qwen2.5-0.5B-Instruct"):
        self.tok = AutoTokenizer.from_pretrained(nama)
        self.m = AutoModelForCausalLM.from_pretrained(nama, torch_dtype=torch.float32).eval()

    def ids(self, pesan):
        if isinstance(pesan, str): pesan = [{"role": "user", "content": pesan}]
        return self.tok.apply_chat_template(pesan, add_generation_prompt=True,
                                            return_tensors="pt")

    def logprob(self, pesan, pilihan):
        """Log-peluang token pertama setiap pilihan sebagai awal jawaban."""
        with torch.no_grad(): z = self.m(self.ids(pesan)).logits[0, -1]
        lp = z.log_softmax(-1)
        return [lp[self.tok.encode(p, add_special_tokens=False)[0]].item() for p in pilihan]

    def tulis(self, pesan, maks=80):
        x = self.ids(pesan)
        with torch.no_grad():
            o = self.m.generate(x, attention_mask=torch.ones_like(x),
                                do_sample=False,
                                max_new_tokens=maks)
        return self.tok.decode(o[0][x.shape[1]:], skip_special_tokens=True).strip()
