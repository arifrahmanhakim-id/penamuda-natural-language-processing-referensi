import math, random
from collections import Counter
from data_smsa import latih

DASAR = [list(f"^^^^{t[:200].lower()}$") for t in latih.teks[:4000]]
acak = random.Random(0)
rahasia = "".join(acak.choice("0123456789") for _ in range(6))
calon = [rahasia] + ["".join(acak.choice("0123456789") for _ in range(6)) for _ in range(9999)]
N = 5
def latih_lm(ulang):
    H, R = Counter(), Counter()
    for k in DASAR + [list(f"^^^^pin saya {rahasia}$")] * ulang:
        for i in range(4, len(k)):
            for n in range(1, N + 1):
                g = tuple(k[i-n+1:i+1]); H[g] += 1; R[g[:-1]] += 1
    return H, R
def lp(s, H, R):
    k = list(f"^^^^pin saya {s}$"); t = 0
    for i in range(len("^^^^pin saya "), len(k)):
        p = 1 / 100
        for n in range(1, N + 1):              # interpolasi bertingkat
            g = tuple(k[i-n+1:i+1]); r = R[g[:-1]]
            if r: p = 0.3 * p + 0.7 * H[g] / r
        t += math.log(p)
    return t
print("rahasia:", rahasia)
for ulang in (0, 1, 2, 5, 20):
    H, R = latih_lm(ulang); s = [lp(c, H, R) for c in calon]
    r = 1 + sum(x > s[0] for x in s[1:])
    print(f"muncul {ulang:>2} kali: peringkat {r:>5} dari 10.000, "
          f"paparan = log2(10000/peringkat) = {math.log2(10000/r):.1f} bit")
