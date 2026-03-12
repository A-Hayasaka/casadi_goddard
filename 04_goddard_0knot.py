"""Goddard rocket problem (single phase) - maximize altitude."""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Rocket parameters (non-dimensional)
g0 = 1.0
H0 = 1.0
V0 = 0.0
M0 = 1.0
Tc = 3.5
Hc = 500
Vc = 620
Mc = 0.6
c = 0.5 * np.sqrt(g0 * H0)
Mf = Mc * M0
Dc = 0.5 * Vc * M0 / g0
T_max = Tc * g0 * M0

N = 50
tau, w = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

opti = ca.Opti()
h_var = opti.variable(N)  # altitude
v = opti.variable(N)  # velocity
m = opti.variable(N)  # mass
T = opti.variable(N)  # thrust (control)
tf = opti.variable()  # final time

hs = tf / 2.0

for i in range(N):
    drag_i = Dc * v[i] ** 2 * ca.exp(-Hc * (h_var[i] - H0) / H0)
    g_i = g0 * (H0 / h_var[i]) ** 2
    opti.subject_to(ca.mtimes(D_ca[i, :], h_var) == hs * v[i])
    opti.subject_to(ca.mtimes(D_ca[i, :], v) == hs * ((T[i] - drag_i) / m[i] - g_i))
    opti.subject_to(ca.mtimes(D_ca[i, :], m) == hs * (-T[i] / c))

# Boundary conditions
opti.subject_to(h_var[0] == H0)
opti.subject_to(v[0] == V0)
opti.subject_to(m[0] == M0)
opti.subject_to(v[-1] == 0.0)
opti.subject_to(m[-1] == Mf)

# Bounds
opti.subject_to(h_var >= H0)
opti.subject_to(v >= 0.0)
opti.subject_to(m >= Mf)
opti.subject_to(m <= M0)
opti.subject_to(T >= 0.0)
opti.subject_to(T <= T_max)
opti.subject_to(tf >= 0.1)

# Objective: maximize final altitude
opti.minimize(-h_var[-1])

# Initial guess
opti.set_initial(h_var, np.linspace(1.0, 1.01, N))
opti.set_initial(v, np.zeros(N))
opti.set_initial(m, np.linspace(1.0, 0.6, N))
opti.set_initial(T, T_max * np.ones(N) * 0.5)
opti.set_initial(tf, 0.3)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 500, "tol": 1e-10})
sol = opti.solve()

h_sol = sol.value(h_var)
v_sol = sol.value(v)
m_sol = sol.value(m)
T_sol = sol.value(T)
tf_sol = sol.value(tf)
time = (tau + 1) / 2 * tf_sol

drag_sol = Dc * v_sol**2 * np.exp(-Hc * (h_sol - H0) / H0)
g_sol = g0 * (H0 / h_sol) ** 2

print(f"Max altitude: {h_sol[-1]:.6f}")
print(f"Final time:   {tf_sol:.6f}")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(time, h_sol, "o-")
axes[0, 0].set_title("Altitude")
axes[0, 0].set_ylabel("h [-]")
axes[0, 0].grid(True)

axes[0, 1].plot(time, v_sol, "o-")
axes[0, 1].set_title("Velocity")
axes[0, 1].set_ylabel("v [-]")
axes[0, 1].grid(True)

axes[1, 0].plot(time, m_sol, "o-")
axes[1, 0].set_title("Mass")
axes[1, 0].set_xlabel("time [-]")
axes[1, 0].set_ylabel("m [-]")
axes[1, 0].grid(True)

axes[1, 1].plot(time, T_sol, "o-", label="Thrust")
axes[1, 1].plot(time, drag_sol, "o-", label="Drag")
axes[1, 1].plot(time, g_sol, "o-", label="Gravity")
axes[1, 1].set_title("Forces")
axes[1, 1].set_xlabel("time [-]")
axes[1, 1].legend()
axes[1, 1].grid(True)
plt.tight_layout()
plt.savefig("output/04_goddard_0knot.png")
