"""Brachistochrone: Tokyo-Osaka 600 km tunnel problem.

All opti variables non-dimensionalized: x/uL, y/uL, v/uV, t/uT.
"""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Physical parameters
g = 9.8  # m/s^2
L = 600000  # goal distance [m]
N = 30

# Scaling
uL = L  # length scale
uV = np.sqrt(g * uL)  # velocity scale (free-fall over L)
uT = uL / uV  # time scale

# Non-dimensional gravity
g_nd = g * uT / uV  # = g * uL / (g*uL) = 1.0

tau, w = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

opti = ca.Opti()
# Non-dimensional variables
X = opti.variable(N)  # x / uL
Y = opti.variable(N)  # y / uL
V = opti.variable(N)  # v / uV
theta = opti.variable(N)  # angle [rad]
tf = opti.variable()  # tf / uT

h = tf / 2.0

for i in range(N):
    opti.subject_to(ca.mtimes(D_ca[i, :], X) == h * V[i] * ca.sin(theta[i]))
    opti.subject_to(ca.mtimes(D_ca[i, :], Y) == h * V[i] * ca.cos(theta[i]))
    opti.subject_to(ca.mtimes(D_ca[i, :], V) == h * g_nd * ca.cos(theta[i]))

# Boundary conditions (non-dimensional)
opti.subject_to(X[0] == 0.0)
opti.subject_to(Y[0] == 0.0)
opti.subject_to(V[0] == 0.0)
opti.subject_to(X[-1] == 1.0)  # L/uL = 1
opti.subject_to(Y[-1] == 0.0)

# Path constraints
opti.subject_to(X >= 0)
opti.subject_to(Y >= 0)
opti.subject_to(X <= 1.0)
opti.subject_to(theta >= 0)
opti.subject_to(theta <= np.pi)

opti.minimize(tf)

# Initial guess
half = N // 2
opti.set_initial(X, np.linspace(0, 1, N))
y_peak = 0.5  # half of L
opti.set_initial(
    Y, np.concatenate([np.linspace(0, y_peak, half), np.linspace(y_peak, 0, N - half)])
)
opti.set_initial(
    V, np.concatenate([np.linspace(0, 1.0, half), np.linspace(1.0, 0, N - half)])
)
opti.set_initial(theta, np.linspace(0, np.pi, N))
opti.set_initial(tf, 600.0 / uT)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 1000})
sol = opti.solve()

# Convert back to physical units
x_sol = sol.value(X) * uL
y_sol = sol.value(Y) * uL
v_sol = sol.value(V) * uV
theta_sol = sol.value(theta)
tf_sol = sol.value(tf) * uT
time = (tau + 1) / 2 * tf_sol

print(f"Optimal time: {tf_sol:.2f} s")
print(f"Max depth:    {np.max(y_sol) / 1000:.2f} km")

fig, axes = plt.subplots(2, 1, figsize=(8, 6))
axes[0].plot(time, x_sol / 1000, "o-", label="x [km]")
axes[0].plot(time, y_sol / 1000, "o-", label="y [km]")
axes[0].plot(time, v_sol, "o-", label="v [m/s]")
axes[0].set_ylabel("position [km], velocity [m/s]")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(time, theta_sol, "o-", label="theta")
axes[1].set_xlabel("time [s]")
axes[1].set_ylabel("angle [rad]")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.savefig("output/02_brachistochrone_tokyo_plot.png")

plt.figure()
plt.plot(x_sol / 1000, y_sol / 1000, "o-", label="trajectory")
plt.axhline(0, color="k")
plt.axvline(0, color="k")
plt.axvline(L / 1000, color="k")
plt.xlabel("x [km]")
plt.ylabel("y [km]")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.gca().invert_yaxis()
plt.savefig("output/02_brachistochrone_tokyo_traj.png")
