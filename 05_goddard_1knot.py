"""Goddard rocket problem with 1 knot (two phases) - maximize altitude."""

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

N1, N2 = 25, 25  # nodes per phase
tau1, w1 = lgl_nodes_weights(N1)
tau2, w2 = lgl_nodes_weights(N2)
D1 = differentiation_matrix(tau1)
D2 = differentiation_matrix(tau2)
D1_ca = ca.DM(D1)
D2_ca = ca.DM(D2)

opti = ca.Opti()

# Phase 1 variables
h1 = opti.variable(N1)
v1 = opti.variable(N1)
m1 = opti.variable(N1)
T1 = opti.variable(N1)
ts0 = opti.variable()  # phase 1 final time

# Phase 2 variables
h2 = opti.variable(N2)
v2 = opti.variable(N2)
m2 = opti.variable(N2)
T2 = opti.variable(N2)
tf = opti.variable()  # total final time

hs1 = ts0 / 2.0
hs2 = (tf - ts0) / 2.0

# Phase 1 dynamics
for i in range(N1):
    drag_i = Dc * v1[i] ** 2 * ca.exp(-Hc * (h1[i] - H0) / H0)
    g_i = g0 * (H0 / h1[i]) ** 2
    opti.subject_to(ca.mtimes(D1_ca[i, :], h1) == hs1 * v1[i])
    opti.subject_to(
        ca.mtimes(D1_ca[i, :], v1) == hs1 * ((T1[i] - drag_i) / m1[i] - g_i)
    )
    opti.subject_to(ca.mtimes(D1_ca[i, :], m1) == hs1 * (-T1[i] / c))

# Phase 2 dynamics
for i in range(N2):
    drag_i = Dc * v2[i] ** 2 * ca.exp(-Hc * (h2[i] - H0) / H0)
    g_i = g0 * (H0 / h2[i]) ** 2
    opti.subject_to(ca.mtimes(D2_ca[i, :], h2) == hs2 * v2[i])
    opti.subject_to(
        ca.mtimes(D2_ca[i, :], v2) == hs2 * ((T2[i] - drag_i) / m2[i] - g_i)
    )
    opti.subject_to(ca.mtimes(D2_ca[i, :], m2) == hs2 * (-T2[i] / c))

# Boundary conditions
opti.subject_to(h1[0] == H0)
opti.subject_to(v1[0] == V0)
opti.subject_to(m1[0] == M0)
opti.subject_to(v2[-1] == 0.0)
opti.subject_to(m2[-1] == Mf)

# Phase 1 fixed burn time
opti.subject_to(ts0 == 0.075)

# Knotting conditions (state continuity)
opti.subject_to(h2[0] == h1[-1])
opti.subject_to(v2[0] == v1[-1])
opti.subject_to(m2[0] == m1[-1])

# Bounds
for var in [h1, h2]:
    opti.subject_to(var >= H0)
for var in [v1, v2]:
    opti.subject_to(var >= 0.0)
for var in [m1, m2]:
    opti.subject_to(var >= Mf)
    opti.subject_to(var <= M0)
for var in [T1, T2]:
    opti.subject_to(var >= 0.0)
    opti.subject_to(var <= T_max)
opti.subject_to(tf >= 0.1)
opti.subject_to(ts0 >= 0.05)

# Objective: maximize final altitude
opti.minimize(-h2[-1])

# Initial guess
opti.set_initial(h1, np.linspace(1.0, 1.005, N1))
opti.set_initial(h2, np.linspace(1.005, 1.01, N2))
opti.set_initial(m1, np.linspace(1.0, 0.7, N1))
opti.set_initial(m2, np.linspace(0.7, 0.6, N2))
opti.set_initial(T1, T_max * np.ones(N1))
opti.set_initial(T2, np.zeros(N2))
opti.set_initial(ts0, 0.075)
opti.set_initial(tf, 0.3)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 500, "tol": 1e-10})
sol = opti.solve()

# Extract and concatenate
h1_s, h2_s = sol.value(h1), sol.value(h2)
v1_s, v2_s = sol.value(v1), sol.value(v2)
m1_s, m2_s = sol.value(m1), sol.value(m2)
T1_s, T2_s = sol.value(T1), sol.value(T2)
ts0_s = sol.value(ts0)
tf_s = sol.value(tf)

time1 = (tau1 + 1) / 2 * ts0_s
time2 = ts0_s + (tau2 + 1) / 2 * (tf_s - ts0_s)
time = np.concatenate([time1, time2])
h_sol = np.concatenate([h1_s, h2_s])
v_sol = np.concatenate([v1_s, v2_s])
m_sol = np.concatenate([m1_s, m2_s])
T_sol = np.concatenate([T1_s, T2_s])

drag_sol = Dc * v_sol**2 * np.exp(-Hc * (h_sol - H0) / H0)
g_sol = g0 * (H0 / h_sol) ** 2

print(f"Max altitude: {h_sol[-1]:.6f}")
print(f"Phase 1 time: {ts0_s:.6f}")
print(f"Final time:   {tf_s:.6f}")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(time, h_sol, "o-")
axes[0, 0].axvline(ts0_s, color="k", alpha=0.5)
axes[0, 0].set_title("Altitude")
axes[0, 0].grid(True)

axes[0, 1].plot(time, v_sol, "o-")
axes[0, 1].axvline(ts0_s, color="k", alpha=0.5)
axes[0, 1].set_title("Velocity")
axes[0, 1].grid(True)

axes[1, 0].plot(time, m_sol, "o-")
axes[1, 0].axvline(ts0_s, color="k", alpha=0.5)
axes[1, 0].set_title("Mass")
axes[1, 0].set_xlabel("time [-]")
axes[1, 0].grid(True)

axes[1, 1].plot(time, T_sol, "o-", label="Thrust")
axes[1, 1].plot(time, drag_sol, "o-", label="Drag")
axes[1, 1].plot(time, g_sol, "o-", label="Gravity")
axes[1, 1].axvline(ts0_s, color="k", alpha=0.5)
axes[1, 1].set_title("Forces")
axes[1, 1].set_xlabel("time [-]")
axes[1, 1].legend()
axes[1, 1].grid(True)
plt.tight_layout()
plt.savefig("output/05_goddard_1knot.png")
