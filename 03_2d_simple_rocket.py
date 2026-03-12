"""2D simple rocket with constant acceleration and heading control."""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Parameters
a = 1.0  # acceleration
N = 20

tau, w = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

opti = ca.Opti()
U = opti.variable(N)  # velocity x
V = opti.variable(N)  # velocity y
X = opti.variable(N)  # position x
Y = opti.variable(N)  # position y
beta = opti.variable(N)  # heading angle
tf = opti.variable()

h = tf / 2.0

for i in range(N):
    opti.subject_to(ca.mtimes(D_ca[i, :], U) == h * a * ca.cos(beta[i]))
    opti.subject_to(ca.mtimes(D_ca[i, :], V) == h * a * ca.sin(beta[i]))
    opti.subject_to(ca.mtimes(D_ca[i, :], X) == h * U[i])
    opti.subject_to(ca.mtimes(D_ca[i, :], Y) == h * V[i])

# Boundary conditions
opti.subject_to(U[0] == 0.0)
opti.subject_to(V[0] == 0.0)
opti.subject_to(X[0] == 0.0)
opti.subject_to(Y[0] == 0.0)
opti.subject_to(U[-1] == 1.0)
opti.subject_to(V[-1] == 0.0)
opti.subject_to(Y[-1] == 1.0)

# Control bounds
opti.subject_to(beta >= -np.pi / 2)
opti.subject_to(beta <= np.pi / 2)
opti.subject_to(tf >= 0.1)

opti.minimize(tf)

# Initial guess
opti.set_initial(tf, 2.0)
opti.set_initial(X, np.linspace(0, 1, N))
opti.set_initial(Y, np.linspace(0, 1, N))

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 300})
sol = opti.solve()

u_sol = sol.value(U)
v_sol = sol.value(V)
x_sol = sol.value(X)
y_sol = sol.value(Y)
beta_sol = sol.value(beta)
tf_sol = sol.value(tf)
time = (tau + 1) / 2 * tf_sol

print(f"Optimal time: {tf_sol:.6f}")

fig, axes = plt.subplots(3, 1, figsize=(8, 8))
axes[0].plot(time, u_sol, "o-", label="u")
axes[0].plot(time, v_sol, "o-", label="v")
axes[0].set_ylabel("velocity [m/s]")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(time, x_sol, "o-", label="x")
axes[1].plot(time, y_sol, "o-", label="y")
axes[1].set_ylabel("position [m]")
axes[1].legend()
axes[1].grid(True)

axes[2].plot(time, beta_sol, "o-", label="beta")
axes[2].set_xlabel("time [s]")
axes[2].set_ylabel("angle [rad]")
axes[2].legend()
axes[2].grid(True)
plt.tight_layout()
plt.savefig("output/03_2d_simple_rocket.png")

plt.figure()
plt.plot(x_sol, y_sol, "o-", label="trajectory")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.savefig("output/03_2d_simple_rocket_traj.png")
