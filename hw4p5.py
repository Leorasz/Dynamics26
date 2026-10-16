import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

a, b, c = 0.2, 0.2, 5.7
k, n, m = 1.0, 1.0, 1.0

def driver(t, X):
    x, y, z = X
    return [-y - z, x + a*y, b + z*(x - c)]

def controlled(t, X, xd, yd, zd):
    xr, yr, zr = X
    ex, ey, ez = xr - xd, yr - yd, zr - zd
    u1 = ez - k*ex
    u2 = -(a + n)*ey
    u3 = -ex*ez - (xd - c)*ez - zd*ex - m*ez
    return [-yr - zr + u1,
            xr + a*yr + u2,
            b + zr*(xr - c) + u3]

solD = solve_ivp(driver, [0, 200], [1, 1, 1], rtol=1e-6, atol=1e-6, dense_output=True)
t = np.linspace(50, 200, 5000)
XD = solD.sol(t)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(XD[0], XD[1], XD[2], lw=0.4)
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
plt.savefig('hw4p5_system.png')
plt.close()

def full(t, Y):
    xd, yd, zd, xr, yr, zr = Y
    dD = driver(t, [xd, yd, zd])
    dR = controlled(t, [xr, yr, zr], xd, yd, zd)
    return dD + dR

sol = solve_ivp(full, [0, 100], [1, 1, 1, -2, 3, 4], rtol=1e-6, atol=1e-6, dense_output=True)
tt = np.linspace(0, 100, 2000)
YY = sol.sol(tt)
ex, ey, ez = YY[3]-YY[0], YY[4]-YY[1], YY[5]-YY[2]

plt.figure()
plt.plot(tt, ex, label='ex')
plt.plot(tt, ey, label='ey')
plt.plot(tt, ez, label='ez')
plt.xlabel('t'); plt.ylabel('error'); plt.legend()
plt.savefig('hw4p5_sync_error.png')
plt.close()
