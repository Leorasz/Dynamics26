import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

mu = 0.2
rho = 20.0

def f(t, state):
    x, y = state
    dx = (1 - mu * x) * x**1.5 - np.sqrt(x) * y
    dy = rho * (x - 1) * y
    return [dx, dy]

sol = solve_ivp(f, [0, 50], [0.5, 0.1], rtol=1e-6, atol=1e-6, dense_output=True)

t = np.linspace(0, 50, 5000)
states = sol.sol(t)
x = states[0]

plt.figure(figsize=(8, 4))
plt.plot(t, x)
plt.xlabel("t")
plt.ylabel("x")
plt.savefig("sawtooth.png", dpi=120, bbox_inches="tight")
plt.close()
