"""Brachistochrone problem solved with CasADi + LGL pseudospectral method."""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Parameters
g = 1.0
goal_x = 1.0
N = 20  # collocation points

# LGL nodes, weights, differentiation matrix
tau, w = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

# Decision variables
opti = ca.Opti()
X = opti.variable(N)  # x position
Y = opti.variable(N)  # y position (depth)
V = opti.variable(N)  # velocity
theta = opti.variable(N)  # control angle
tf = opti.variable()  # final time

# Scaling: t in [0, tf] mapped to tau in [-1, 1]
# dt/dtau = tf/2
h = tf / 2.0

# Dynamics via differentiation matrix: D @ state = h * f(state)
for i in range(N):
    opti.subject_to(ca.mtimes(D_ca[i, :], X) == h * V[i] * ca.sin(theta[i]))
    opti.subject_to(ca.mtimes(D_ca[i, :], Y) == h * V[i] * ca.cos(theta[i]))
    opti.subject_to(ca.mtimes(D_ca[i, :], V) == h * g * ca.cos(theta[i]))

# Boundary conditions
opti.subject_to(X[0] == 0.0)
opti.subject_to(Y[0] == 0.0)
opti.subject_to(V[0] == 0.0)
opti.subject_to(X[-1] == goal_x)

# Bounds
opti.subject_to(tf >= 0.1)
opti.subject_to(Y >= 0)
opti.subject_to(theta >= 0)

# Objective: minimize time
opti.minimize(tf)

# Initial guess
t_guess = np.linspace(0, 2, N)
opti.set_initial(X, np.linspace(0, goal_x, N))
opti.set_initial(Y, np.linspace(0, goal_x / np.sqrt(3), N))
opti.set_initial(theta, np.deg2rad(30) * np.ones(N))
opti.set_initial(tf, 2.0)

# Solve
opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 300})
sol = opti.solve()

# Extract solution
x_sol = sol.value(X)
y_sol = sol.value(Y)
v_sol = sol.value(V)
theta_sol = sol.value(theta)
tf_sol = sol.value(tf)
time = (tau + 1) / 2 * tf_sol

print(f"Optimal time: {tf_sol:.6f}")

# Plot
fig, axes = plt.subplots(2, 1, figsize=(8, 6))
axes[0].plot(time, x_sol, "o-", label="x")
axes[0].plot(time, y_sol, "o-", label="y")
axes[0].set_ylabel("position")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(time, theta_sol, "o-", label="theta")
axes[1].set_xlabel("time [s]")
axes[1].set_ylabel("angle [rad]")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.savefig("output/01_brachistochrone_plot.png")

plt.figure()
plt.plot(x_sol, y_sol, "o-", label="trajectory")
plt.axhline(0, color="k")
plt.axvline(0, color="k")
plt.axvline(goal_x, color="k")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.gca().invert_yaxis()
plt.savefig("output/01_brachistochrone_traj.png")
