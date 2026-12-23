import numpy as np
np.set_printoptions(precision=3, suppress=True)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

X = np.array([[1., 0.], [2., 0.], [1., 1.], [0., 1.]])
y = np.array([1., 1., 0., 0.])     # enak, enak enak, tidak enak, tidak
w, b = np.zeros(2), 0.0
for langkah in range(1, 101):
    p = sigmoid(X @ w + b)
    gw, gb = X.T @ (p - y) / len(y), (p - y).mean()
    w, b = w - 1.0 * gw, b - 1.0 * gb
    if langkah in (1, 2, 10, 100):
        p = sigmoid(X @ w + b)
        L = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
        print(f"langkah {langkah:>3}: w={w} b={b:.3f} loss={L:.3f}")
print("Peluang akhir:", sigmoid(X @ w + b))
