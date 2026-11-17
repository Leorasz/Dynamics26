import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar
import matplotlib.pyplot as plt

a = 0.2
b = 0.2
c = 5.7

def rossler(t, state):
    x, y, z = state
    return [-y - z, x + a * y, b + z * (x - c)]

def event_y0(t, state):
    return state[1]

event_y0.direction = -1
event_y0.terminal = False

sol = solve_ivp(rossler, [0, 3000], [1., 1., 1.], events=event_y0, dense_output=True, rtol=1e-8, atol=1e-8)

poincare_list = []
for te in sol.t_events[0]:
    if te > 200:
        st = sol.sol(te)
        if st[0] < 0:
            poincare_list.append([st[0], st[2]])

poincare = np.array(poincare_list)
print("Poincare points:", len(poincare))

t_atr = sol.t[sol.t > 200]
states = sol.sol(t_atr)
idx = np.linspace(0, states.shape[1] - 1, 8000).astype(int)
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(projection="3d")
ax.plot(states[0, idx], states[1, idx], states[2, idx], lw=0.3, alpha=0.7)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
plt.savefig("attractor.png", dpi=120, bbox_inches="tight")
plt.close()

xs = poincare[:, 0]
zs = poincare[:, 1]
xs_n = xs[:-1]
xs_np1 = xs[1:]

plt.figure(figsize=(6, 5))
plt.plot(xs, zs, ".", ms=1)
plt.xlabel(r"$x_n$")
plt.ylabel(r"$z_n$")
plt.savefig("xz_poincare.png", dpi=120)
plt.close()

plt.figure(figsize=(6, 5))
plt.plot(xs_n, xs_np1, ".", ms=1)
plt.xlabel(r"$x_n$")
plt.ylabel(r"$x_{n+1}$")
plt.savefig("xx_poincare.png", dpi=120)
plt.close()

deg = 10
P = np.poly1d(np.polyfit(xs_n, xs_np1, deg))
Q = np.poly1d(np.polyfit(xs, zs, deg))

def P_iter(x, k):
    for _ in range(k):
        x = P(x)
    return x

x_min, x_max = xs.min(), xs.max()
x_grid = np.linspace(x_min, x_max, 2000)

orbits = {}
for k in range(1, 4):
    def func(x):
        return P_iter(x, k) - x
    cand = []
    for i in range(len(x_grid) - 1):
        if func(x_grid[i]) * func(x_grid[i + 1]) < 0:
            try:
                res = root_scalar(func, bracket=[x_grid[i], x_grid[i + 1]], xtol=1e-10)
                if res.converged:
                    cand.append(res.root)
            except Exception:
                pass
    uniq = []
    for r in sorted(cand):
        if not any(abs(r - u) < 1e-5 for u in uniq):
            uniq.append(r)
    valid = []
    for r in uniq:
        lower = any(abs(P_iter(r, m) - r) < 1e-4 for m in range(1, k))
        if not lower and abs(func(r)) < 1e-5:
            valid.append(r)
    orbits[k] = valid
    print("period", k, ":", valid)

def integrate_orbit(x0, periods, fname):
    z0 = Q(x0)
    T = periods * 12
    orb = solve_ivp(rossler, [0, T], [x0, 0., z0], dense_output=True, rtol=1e-9, atol=1e-9)
    def ev(t, s):
        return s[1]
    ev.direction = -1
    ev.terminal = False
    orb_ev = solve_ivp(rossler, [0, T], [x0, 0., z0], events=ev, rtol=1e-9)
    if len(orb_ev.t_events[0]) > periods:
        t_end = orb_ev.t_events[0][periods]
    else:
        t_end = T
    ts = np.linspace(0, min(t_end * 3, T), 3000)
    st = orb.sol(ts)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot(st[0], st[1], st[2], lw=1.5)
    ax.set_title(f"Period {periods} orbit, x0={x0:.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close()

for k in orbits:
    for j, x0 in enumerate(orbits[k]):
        integrate_orbit(x0, k, f"period{k}_{j}.png")
