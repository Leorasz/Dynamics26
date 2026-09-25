import numpy as np
import matplotlib.pyplot as plt

N = 401
x = np.linspace(-1.0, 1.0, N)
X, Y = np.meshgrid(x, x, indexing="ij")
K = 1.0 / (1.0 + (X - Y) ** 2)

def T(f, lam):
    integ = np.trapezoid(K * f[None, :], x, axis=1)
    return np.sin(2.0 * np.pi * x) + lam * integ

def run(lam, f0, niter=20):
    f = np.array(f0, dtype=float)
    print("lambda =", lam)
    for k in range(niter):
        fn = T(f, lam)
        err = np.max(np.abs(fn - f))
        nrm = np.max(np.abs(fn))
        print(k + 1, err, nrm)
        f = fn
    return f

lam0 = 2.0 / np.pi
print("lambda0 =", lam0)

f0 = np.zeros(N)
f1 = np.ones(N)
fs = np.sin(2.0 * np.pi * x)

a = run(0.4, f0)
b = run(0.4, f1)
c = run(0.4, fs)
d = run(-0.4, f0)
e = run(0.8, f0)
f = run(0.8, f1)

plt.plot(x, a, label="0.4 from 0")
plt.plot(x, b, "--", label="0.4 from 1")
plt.plot(x, d, label="-0.4 from 0")
plt.plot(x, e, label="0.8 from 0")
plt.plot(x, f, label="0.8 from 1")
plt.plot(x, fs, "k:", label="sin(2 pi x)")
plt.legend()
plt.grid(True)
plt.show()
