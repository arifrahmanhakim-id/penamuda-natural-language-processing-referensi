from collections import Counter

korpus = ["saya suka nasi", "saya suka teh", "dia suka nasi"]
kalimat = [["<s>"] + k.split() + ["</s>"] for k in korpus]

unigram, bigram = Counter(), Counter()
for k in kalimat:
    for a, b in zip(k, k[1:]):
        unigram[a] += 1
        bigram[(a, b)] += 1
V = len({w for k in kalimat for w in k} - {"<s>"}) + 1   # +1 untuk kata tak dikenal

def p_bigram(a, b, alpha=0.0):
    # alpha=0: estimasi MLE; alpha=1: penghalusan Laplace
    return (bigram[(a, b)] + alpha) / (unigram[a] + alpha * V)

def evaluasi(teks, alpha):
    k = ["<s>"] + teks.split() + ["</s>"]
    p = 1.0
    for a, b in zip(k, k[1:]):
        p *= p_bigram(a, b, alpha) if unigram[a] or alpha else 0.0
    n = len(k) - 1
    return p, (p ** (-1 / n) if p > 0 else float("inf"))

print("V =", V)
for alpha in (0, 1):
    print("MLE" if alpha == 0 else "Laplace")
    for teks in ["saya suka nasi", "dia suka teh", "dia suka kopi"]:
        p, pp = evaluasi(teks, alpha)
        print(f"  {teks:<15} P = {p:.4f}   perplexity = {pp:.3f}")
