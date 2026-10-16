import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

alpha, beta = 1.0, 0.5
eps0 = 2*alpha*beta**1.5
print('eps0 =', eps0)

def governor(t, X, eps):
    x, y, z = X
    return [y,
            np.sin(x)*(z**2*np.cos(x)-1)-eps*y,
            alpha*(np.cos(x)-beta)]

xeq = np.arccos(beta)
zeq = 1/np.sqrt(beta)
ic = [xeq+0.1, 0.0, zeq+0.1]

for eps in [eps0+0.5, eps0-0.3]:
    sol = solve_ivp(governor, [0, 200], ic, args=(eps,), rtol=1e-6, atol=1e-6, dense_output=True)
    t = np.linspace(50, 200, 4000)
    X = sol.sol(t)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(X[0], X[1], X[2], lw=0.5)
    ax.set_title(f'eps={eps:.3f}')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    plt.savefig(f'governor_eps_{eps:.3f}.png')
    plt.close()
