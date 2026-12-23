import numpy as np
np.set_printoptions(precision=3, suppress=True)

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V):
    d_k = Q.shape[-1]
    skor = Q @ K.T / np.sqrt(d_k)          # (n, n)
    bobot = softmax(skor)                  # setiap baris berjumlah 1
    return bobot @ V, bobot

# Tiga token, d_k = 2 (Q = K agar mudah dihitung manual)
Q = K = np.array([[1., 0.], [0., 1.], [1., 1.]])
V = np.array([[1., 0.], [0., 2.], [1., 1.]])
keluaran, bobot = attention(Q, K, V)
print("Bobot attention:\n", bobot)
print("Keluaran:\n", keluaran)
