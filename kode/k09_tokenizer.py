import re
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from transformers import AutoTokenizer
from data_smsa import latih, uji

tk = Tokenizer(models.BPE(unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Whitespace()
tk.train_from_iterator(latih.teks.str.lower(), trainers.BpeTrainer(
    vocab_size=8000, special_tokens=["<unk>"]))
qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
indo = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")

teks = uji.teks.str.lower().tolist()
n_kata = sum(len(re.findall(r"\w+|[^\w\s]", t)) for t in teks)
for nama, f, v in [
    ("BPE dilatih di SmSA", lambda t: tk.encode(t).tokens, 8000),
    ("IndoBERT (WordPiece)", indo.tokenize, len(indo)),
    ("Qwen2.5 (BPE)", qwen.tokenize, len(qwen))]:
    n = sum(len(f(t)) for t in teks)
    print(f"{nama:<21} kosakata={v:>6}  token/kata={n/n_kata:.2f}")
    print("   ", f("pelayanannya mengecewakan sekali"))
