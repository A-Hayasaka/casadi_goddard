"""Two-stage rocket ascent with stage separation - maximize altitude.

All opti variables are non-dimensionalized.
"""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Constants
GMe = 3.986004418e14
Re = 6371.0e3
g0_const = 9.80665

# Rocket
M0_total = 5000.0
M0_1st = 3000.0
M0_2nd = 2000.0
Mc_frac = 0.4
Cd = 0.2
area = 10.0
Isp = 300.0
max_thrust_ratio = 2.0
T_max_N = max_thrust_ratio * M0_total * g0_const
Mf_2nd = M0_2nd * Mc_frac
stage_dry = 1200.0

beta_atm = 1 / 8500.0
rho0 = 1.225

# Scaling
uR = Re
uV = np.sqrt(GMe / Re)
uM = M0_total
uT = uR / uV
uF = uM * uV / uT

g0_nd = g0_const * uT / uV
Isp_nd = Isp / uT
T_max_nd = T_max_N / uF

N1, N2 = 25, 25
tau1, _ = lgl_nodes_weights(N1)
tau2, _ = lgl_nodes_weights(N2)
D1 = differentiation_matrix(tau1)
D2 = differentiation_matrix(tau2)
D1_ca = ca.DM(D1)
D2_ca = ca.DM(D2)

opti = ca.Opti()

# Phase 1 (non-dimensional)
R1 = opti.variable(N1)
v1 = opti.variable(N1)
m1 = opti.variable(N1)
T1c = opti.variable(N1)
ts = opti.variable()

# Phase 2 (non-dimensional)
R2 = opti.variable(N2)
v2 = opti.variable(N2)
m2 = opti.variable(N2)
T2c = opti.variable(N2)
tf = opti.variable()


def add_dynamics(D_mat, Ni, R_var, v_var, m_var, T_var, h_scale):
    for i in range(Ni):
        h_alt = ca.fmax(R_var[i] - 1.0, 0.0) * uR
        rho_i = rho0 * ca.exp(-beta_atm * h_alt)
        drag_nd = 0.5 * rho_i * (v_var[i] * uV) ** 2 * Cd * area / uF
        g_nd = (1.0 / R_var[i]) ** 2

        opti.subject_to(ca.mtimes(D_mat[i, :], R_var) == h_scale * v_var[i])
        opti.subject_to(
            ca.mtimes(D_mat[i, :], v_var)
            == h_scale * ((T_var[i] - drag_nd) / m_var[i] - g_nd)
        )
        opti.subject_to(
            ca.mtimes(D_mat[i, :], m_var) == h_scale * (-T_var[i] / (g0_nd * Isp_nd))
        )


hs1 = ts / 2.0
hs2 = (tf - ts) / 2.0
add_dynamics(D1_ca, N1, R1, v1, m1, T1c, hs1)
add_dynamics(D2_ca, N2, R2, v2, m2, T2c, hs2)

# Boundary conditions (non-dimensional)
opti.subject_to(R1[0] == 1.0)
opti.subject_to(v1[0] == 0.0)
opti.subject_to(m1[0] == M0_total / uM)
opti.subject_to(v2[-1] == 0.0)
opti.subject_to(m2[-1] == Mf_2nd / uM)

# Knotting
opti.subject_to(R2[0] == R1[-1])
opti.subject_to(v2[0] == v1[-1])
opti.subject_to(m1[-1] == m2[0] + stage_dry / uM)

# Bounds
for var in [R1, R2]:
    opti.subject_to(var >= 1.0)
for var in [v1, v2]:
    opti.subject_to(var >= 0.0)
opti.subject_to(m1 >= Mf_2nd / uM)
opti.subject_to(m1 <= M0_total / uM)
opti.subject_to(m2 >= Mf_2nd / uM)
opti.subject_to(m2 <= M0_total / uM)
for var in [T1c, T2c]:
    opti.subject_to(var >= 0.0)
    opti.subject_to(var <= T_max_nd)
opti.subject_to(ts >= 50.0 / uT)
opti.subject_to(tf >= 50.0 / uT)

opti.minimize(-R2[-1])

# Initial guess
opti.set_initial(R1, np.linspace(1.0, 1.0 + 20e3 / uR, N1))
opti.set_initial(R2, np.linspace(1.0 + 20e3 / uR, 1.0 + 50e3 / uR, N2))
opti.set_initial(m1, np.linspace(1.0, 0.5, N1))
opti.set_initial(m2, np.linspace(M0_2nd / uM, Mf_2nd / uM, N2))
opti.set_initial(T1c, T_max_nd * np.ones(N1) * 0.5)
opti.set_initial(T2c, T_max_nd * np.ones(N2) * 0.3)
opti.set_initial(ts, 300.0 / uT)
opti.set_initial(tf, 600.0 / uT)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 500, "tol": 1e-10})
sol = opti.solve()

# Convert back
R1_s = sol.value(R1) * uR
R2_s = sol.value(R2) * uR
v1_s = sol.value(v1) * uV
v2_s = sol.value(v2) * uV
m1_s = sol.value(m1) * uM
m2_s = sol.value(m2) * uM
T1_s = sol.value(T1c) * uF
T2_s = sol.value(T2c) * uF
ts_s = sol.value(ts) * uT
tf_s = sol.value(tf) * uT

time1 = (tau1 + 1) / 2 * ts_s
time2 = ts_s + (tau2 + 1) / 2 * (tf_s - ts_s)
time = np.concatenate([time1, time2])
R_sol = np.concatenate([R1_s, R2_s])
v_sol = np.concatenate([v1_s, v2_s])
m_sol = np.concatenate([m1_s, m2_s])
T_sol = np.concatenate([T1_s, T2_s])

rho_sol = rho0 * np.exp(-beta_atm * np.maximum(R_sol - Re, 0))
drag_sol = 0.5 * rho_sol * v_sol**2 * Cd * area
g_sol = GMe / R_sol**2

print(f"Max altitude: {(R_sol[-1] - Re) / 1000:.2f} km")
print(f"Stage sep:    {ts_s:.2f} s")
print(f"Final time:   {tf_s:.2f} s")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(time, (R_sol - Re) / 1000, "o-")
axes[0, 0].axvline(ts_s, color="k", alpha=0.5)
axes[0, 0].set_title("Altitude [km]")
axes[0, 0].grid(True)

axes[0, 1].plot(time, v_sol, "o-")
axes[0, 1].axvline(ts_s, color="k", alpha=0.5)
axes[0, 1].set_title("Velocity [m/s]")
axes[0, 1].grid(True)

axes[1, 0].plot(time, m_sol, "o-")
axes[1, 0].axvline(ts_s, color="k", alpha=0.5)
axes[1, 0].set_title("Mass [kg]")
axes[1, 0].set_xlabel("time [s]")
axes[1, 0].grid(True)

axes[1, 1].plot(time, T_sol / 1000, "o-", label="Thrust")
axes[1, 1].plot(time, drag_sol / 1000, "o-", label="Drag")
axes[1, 1].plot(time, m_sol * g_sol / 1000, "o-", label="Weight")
axes[1, 1].axvline(ts_s, color="k", alpha=0.5)
axes[1, 1].set_title("Forces [kN]")
axes[1, 1].set_xlabel("time [s]")
axes[1, 1].legend()
axes[1, 1].grid(True)
plt.tight_layout()
plt.savefig("output/07_rocket_ascent_two_stage.png")
