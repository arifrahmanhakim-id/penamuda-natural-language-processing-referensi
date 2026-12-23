import numpy as np
# baris = kueri, kolom = dokumen; pasangan benar di diagonal
S = np.array([[0.80, 0.30, 0.10], [0.20, 0.60, 0.50],
              [0.10, 0.40, 0.70]])
for tau in (1.0, 0.1, 0.05):
    e = np.exp(S / tau); P = e / e.sum(1, keepdims=True)
    print(f"tau={tau:<5} P(benar)={np.diag(P).round(3)}  "
          f"loss={-np.log(np.diag(P)).mean():.3f}")
