import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, s, a):
    x, y, z = s
    return [y*z, x - a*y, 1 - x*y]

def Df(s, a):
    x, y, z = s
    return np.array([[0, z, y], [1, -a, 0], [-y, -x, 0]])

def max_le(a, T=150, dt=0.05, discard=50):
    def full(t, u):
        s = u[:3]
        v = u[3:]
        return np.concatenate([f(t, s, a), Df(s, a) @ v])
    u = np.concatenate([[1., 1., 1.], [1., 0., 0.]])
    sol = solve_ivp(full, [0, discard], u, rtol=1e-8, atol=1e-8)
    u = sol.y[:, -1]
    nrm = np.linalg.norm(u[3:])
    u[3:] /= nrm
    lyap = 0.
    n = int(T / dt)
    for _ in range(n):
        sol = solve_ivp(full, [0, dt], u, rtol=1e-8, atol=1e-8)
        u = sol.y[:, -1]
        nrm = np.linalg.norm(u[3:])
        lyap += np.log(nrm)
        u[3:] /= nrm
    return lyap / T

a_vals = np.arange(0.4, 1.71, 0.01)
mu1 = [max_le(a) for a in a_vals]
plt.figure()
plt.plot(a_vals, mu1)
plt.xlabel('a')
plt.ylabel(r'$\mu_1$')
plt.grid()
plt.savefig('p3a.png')
plt.show()

a_win = 1.5
sol = solve_ivp(lambda t, s: f(t, s, a_win), [0, 200], [1, 1, 1], rtol=1e-9, atol=1e-9, dense_output=True)
t = np.linspace(50, 200, 8000)
traj = sol.sol(t).T
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], lw=0.6)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
plt.title(f'a = {a_win}')
plt.savefig('p3b.png')
plt.show()
