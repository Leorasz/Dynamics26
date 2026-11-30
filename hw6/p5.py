import numpy as np
import matplotlib.pyplot as plt

a, b, c, d = 2.4, 1.4, 0.8, 0.5
N = 200000
x = np.zeros(N)
y = np.zeros(N)
x[0], y[0] = 0.1, 0.2
for n in range(N-1):
    x[n+1] = np.sin(b*y[n]) + c*np.sin(b*x[n])
    y[n+1] = np.sin(a*x[n]) + d*np.sin(a*y[n])
pts = np.vstack((x[1000:], y[1000:])).T

plt.figure(figsize=(6,6))
plt.plot(pts[:,0], pts[:,1], '.', ms=0.2, alpha=0.5)
plt.axis('equal')
plt.xlabel('x')
plt.ylabel('y')
plt.savefig('p5a.png')
plt.close()

epsilons = np.logspace(-3, -0.5, 20)
Ns = []
xmin, xmax = pts[:,0].min(), pts[:,0].max()
ymin, ymax = pts[:,1].min(), pts[:,1].max()
for eps in epsilons:
    ix = np.floor((pts[:,0] - xmin)/eps).astype(int)
    iy = np.floor((pts[:,1] - ymin)/eps).astype(int)
    Ns.append(len(set(zip(ix, iy))))
Ns = np.array(Ns)
log_inv_eps = np.log(1/epsilons)
log_N = np.log(Ns)
idx = (epsilons > 0.01) & (epsilons < 0.2)
slope = np.polyfit(log_inv_eps[idx], log_N[idx], 1)[0]
print('estimated dimension:', slope)

plt.figure()
plt.loglog(1/epsilons, Ns, 'o-')
plt.xlabel(r'$1/\varepsilon$')
plt.ylabel(r'$N(\varepsilon)$')
plt.grid(True)
plt.savefig('p5b.png')
plt.close()
