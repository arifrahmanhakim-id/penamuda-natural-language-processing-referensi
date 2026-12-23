"""Norma turunan keadaan ke-T terhadap keadaan awal pada RNN tanh berdimensi 16 dengan bobot acak."""
import numpy as np
r = np.random.default_rng(0); d = 16
W = r.normal(0, 0.6 / np.sqrt(d), (d, d)); U = r.normal(0, 1 / np.sqrt(d), (d, d))
h, J = np.zeros(d), np.eye(d)
for t in range(1, 51):
    h = np.tanh(W @ h + U @ r.normal(size=d))
    J = np.diag(1 - h**2) @ W @ J              # aturan rantai
    if t in (1, 5, 10, 20, 50): print(f"T={t:<3} norma={np.linalg.norm(J):.2e}")
