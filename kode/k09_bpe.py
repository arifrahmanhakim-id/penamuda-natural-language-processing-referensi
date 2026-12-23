from collections import Counter

korpus = Counter({"makan": 5, "makanan": 3, "akan": 4, "ikan": 2})
kata = {w: list(w) + ["_"] for w in korpus}
for langkah in range(1, 6):
    pasangan = Counter()
    for w, s in kata.items():
        for p in zip(s, s[1:]):
            pasangan[p] += korpus[w]
    (a, b), n = pasangan.most_common(1)[0]
    for w, s in kata.items():
        baru, i = [], 0
        while i < len(s):
            if s[i:i+2] == [a, b]: baru.append(a + b); i += 2
            else: baru.append(s[i]); i += 1
        kata[w] = baru
    print(f"{langkah}. gabung {a}+{b} ({n} kali):",
          " | ".join(" ".join(s) for s in kata.values()))
