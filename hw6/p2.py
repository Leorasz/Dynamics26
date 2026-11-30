import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, s):
    x, y, z = s
    return [y*z, x - y, 1 - x*y]

sol = solve_ivp(f, [0, 200], [1, 1, 1], rtol=1e-9, atol=1e-9, dense_output=True)
t = np.linspace(50, 200, 10000)
traj = sol.sol(t).T

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(traj[:,0], traj[:,1], traj[:,2], lw=0.5)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
plt.savefig('p2a.png')
plt.show()

x0 = traj[-1].copy()
s1 = solve_ivp(f, [0, 40], x0, rtol=1e-9, atol=1e-9, dense_output=True)
s2 = solve_ivp(f, [0, 40], x0 + [0, 0, 1e-8], rtol=1e-9, atol=1e-9, dense_output=True)
tt = np.linspace(0, 40, 2000)
d = np.linalg.norm(s1.sol(tt) - s2.sol(tt), axis=0)
logd = np.log(d + 1e-30)
plt.figure()
plt.plot(tt, logd)
plt.xlabel('t')
plt.ylabel('log ||diff||')
plt.savefig('p2b.png')
plt.show()
idx = (tt > 5) & (tt < 20)
slope = np.polyfit(tt[idx], logd[idx], 1)[0]
print(slope)

def Df(s):
    x, y, z = s
    return np.array([[0, z, y], [1, -1, 0], [-y, -x, 0]])

def full(t, u):
    s = u[:3]
    Phi = u[3:].reshape(3, 3)
    return np.concatenate([f(t, s), (Df(s) @ Phi).ravel()])

u0 = np.concatenate([x0, np.eye(3).ravel()])
lyap = np.zeros(3)
dt = 0.05
T = 200
n = int(T / dt)
for _ in range(n):
    solf = solve_ivp(full, [0, dt], u0, rtol=1e-8, atol=1e-8)
    u0 = solf.y[:, -1]
    Phi = u0[3:].reshape(3, 3)
    Q, R = np.linalg.qr(Phi)
    u0[3:] = Q.ravel()
    lyap += np.log(np.abs(np.diag(R)))
lyap /= T
print(lyap)
