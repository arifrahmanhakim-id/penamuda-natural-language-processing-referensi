from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
for teks in ["Pengirimannya sangat lama", "mempermainkannya", "kucing"]:
    print(f"{teks:<26} -> {tok.tokenize(teks)}")
