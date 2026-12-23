import math, re, time, torch
from collections import Counter
from transformers import MarianMTModel, MarianTokenizer

nama = "Helsinki-NLP/opus-mt-id-en"
tok = MarianTokenizer.from_pretrained(nama)
mt = MarianMTModel.from_pretrained(nama).eval()

data = [
 ("Saya sedang membaca buku di perpustakaan.",
  "I am reading a book in the library."),
 ("Harga beras naik karena musim kemarau yang panjang.",
  "The price of rice rose because of the long dry season."),
 ("Anak itu kehujanan sepulang sekolah.",
  "The child was caught in the rain on the way home from school."),
 ("Rapat ditunda sampai hari Senin depan.",
  "The meeting was postponed until next Monday."),
 ("Ibu memasak rendang untuk tamu dari luar kota.",
  "Mother cooked rendang for guests from out of town."),
 ("Pemerintah akan membangun rumah sakit baru di desa ini.",
  "The government will build a new hospital in this village."),
]

def terjemah(teks, balok):
    e = tok([teks], return_tensors="pt")
    with torch.no_grad():
        o = mt.generate(**e, num_beams=balok, max_new_tokens=60,
                        return_dict_in_generate=True, output_scores=True)
    s = mt.compute_transition_scores(o.sequences, o.scores,
        getattr(o, "beam_indices", None), normalize_logits=balok == 1)
    s = s[torch.isfinite(s)]
    return (tok.decode(o.sequences[0], skip_special_tokens=True),
            s.sum().item())

pecah = lambda t: re.findall(r"\w+|[^\w\s]", t.lower())
ng = lambda k, n: Counter(tuple(k[i:i+n]) for i in range(len(k)-n+1))

def bleu(kandidat, acuan):
    cocok, total, c, r = [0]*4, [0]*4, 0, 0
    for h, a in zip(kandidat, acuan):
        h, a = pecah(h), pecah(a); c += len(h); r += len(a)
        for n in range(1, 5):
            H, A = ng(h, n), ng(a, n)
            cocok[n-1] += sum((H & A).values())
            total[n-1] += sum(H.values())
    p = [x / y for x, y in zip(cocok, total)]
    bp = 1 if c > r else math.exp(1 - r / c)
    skor = bp * math.exp(sum(map(math.log, p)) / 4) if min(p) else 0
    return skor, bp, [round(x, 3) for x in p]

if __name__ == "__main__":
    for balok in (1, 5):
        t0 = time.time()
        H = [terjemah(s, balok) for s, _ in data]
        skor, bp, p = bleu([h for h, _ in H], [a for _, a in data])
        print(f"balok={balok}: BLEU={skor:.3f} BP={bp:.3f} p={p} "
              f"waktu={time.time()-t0:.1f} dtk")
        for h, lp in H: print(f"   [{lp:6.2f}] {h}")
