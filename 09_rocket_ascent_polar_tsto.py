"""Polar TSTO - two-stage to orbit with vectored thrust.

All opti variables are non-dimensionalized.
"""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Constants
GMe = 3.986004418e14
Re = 6371.0e3
g0 = 9.80665

# Rocket (per-stage)
M0_stage = [20000.0, 1000.0]
Mdry = [2000.0, 200.0]
Minit = M0_stage[0] + M0_stage[1]
Cd_vals = [0.2, 0.2]
A_vals = [3.14, 3.14]
Isp_vals = [300.0, 350.0]
Tmax_vals = [M0_stage[0] * g0 * 1.5, M0_stage[1] * g0 * 1.5]
MaxG = 8.0
Htarget = 500.0e3
Rtarget = Re + Htarget
Vtarget = np.sqrt(GMe / Rtarget)

beta_atm = 1 / 8500.0
rho0 = 1.225

# Scaling
uR = Re
uV = np.sqrt(GMe / Re)
uM = Minit
uT = uR / uV
uF = uM * uV / uT

g0_nd = g0 * uT / uV
Rtarget_nd = Rtarget / uR
Vtarget_nd = Vtarget / uV
a_limit_nd = MaxG * g0 * uT / uV

N1, N2 = 20, 20
tau1, _ = lgl_nodes_weights(N1)
tau2, _ = lgl_nodes_weights(N2)
D1_ca = ca.DM(differentiation_matrix(tau1))
D2_ca = ca.DM(differentiation_matrix(tau2))

opti = ca.Opti()

# Phase 1 (nd) - m1 = total vehicle mass (stage1 + stage2)
R1 = opti.variable(N1)
th1 = opti.variable(N1)
Vr1 = opti.variable(N1)
Vt1 = opti.variable(N1)
m1 = opti.variable(N1)
Tr1 = opti.variable(N1)
Tt1 = opti.variable(N1)
ts = opti.variable()

# Phase 2 (nd) - m2 = stage2 mass only (after separation)
R2 = opti.variable(N2)
th2 = opti.variable(N2)
Vr2 = opti.variable(N2)
Vt2 = opti.variable(N2)
m2 = opti.variable(N2)
Tr2 = opti.variable(N2)
Tt2 = opti.variable(N2)
tf = opti.variable()


def add_polar_dynamics(
    D_mat, Ni, R_v, th_v, Vr_v, Vt_v, m_v, Tr_v, Tt_v, h_scale, Cd, Ar, Isp_s
):
    Isp_nd = Isp_s / uT
    for i in range(Ni):
        h_alt = ca.fmax(R_v[i] - 1.0, 0.0) * uR
        rho_i = rho0 * ca.exp(-beta_atm * h_alt)
        V_mag_phys = uV * ca.sqrt(Vr_v[i] ** 2 + Vt_v[i] ** 2 + 1e-16)
        Dr_nd = 0.5 * rho_i * V_mag_phys * (Vr_v[i] * uV) * Cd * Ar / uF
        Dt_nd = 0.5 * rho_i * V_mag_phys * (Vt_v[i] * uV) * Cd * Ar / uF
        g_nd = (1.0 / R_v[i]) ** 2
        T_mag = ca.sqrt(Tr_v[i] ** 2 + Tt_v[i] ** 2 + 1e-16)

        opti.subject_to(ca.mtimes(D_mat[i, :], R_v) == h_scale * Vr_v[i])
        opti.subject_to(ca.mtimes(D_mat[i, :], th_v) == h_scale * Vt_v[i] / R_v[i])
        opti.subject_to(
            ca.mtimes(D_mat[i, :], Vr_v)
            == h_scale
            * (Tr_v[i] / m_v[i] - Dr_nd / m_v[i] - g_nd + Vt_v[i] ** 2 / R_v[i])
        )
        opti.subject_to(
            ca.mtimes(D_mat[i, :], Vt_v)
            == h_scale
            * (Tt_v[i] / m_v[i] - Dt_nd / m_v[i] - Vr_v[i] * Vt_v[i] / R_v[i])
        )
        opti.subject_to(
            ca.mtimes(D_mat[i, :], m_v) == h_scale * (-T_mag / (g0_nd * Isp_nd))
        )


hs1 = ts / 2.0
hs2 = (tf - ts) / 2.0

add_polar_dynamics(
    D1_ca, N1, R1, th1, Vr1, Vt1, m1, Tr1, Tt1, hs1, Cd_vals[0], A_vals[0], Isp_vals[0]
)
add_polar_dynamics(
    D2_ca, N2, R2, th2, Vr2, Vt2, m2, Tr2, Tt2, hs2, Cd_vals[1], A_vals[1], Isp_vals[1]
)

# Initial conditions - m1 is total vehicle mass
opti.subject_to(R1[0] == 1.0)
opti.subject_to(th1[0] == 0.0)
opti.subject_to(Vr1[0] == 0.0)
opti.subject_to(Vt1[0] == 0.0)
opti.subject_to(m1[0] == Minit / uM)

# Stage 2 initial mass (after stage 1 dry mass dropped)
opti.subject_to(m2[0] == M0_stage[1] / uM)

# Terminal
opti.subject_to(R2[-1] == Rtarget_nd)
opti.subject_to(Vr2[-1] == 0.0)
opti.subject_to(Vt2[-1] == Vtarget_nd)

# Knotting (state continuity at staging)
opti.subject_to(R2[0] == R1[-1])
opti.subject_to(th2[0] == th1[-1])
opti.subject_to(Vr2[0] == Vr1[-1])
opti.subject_to(Vt2[0] == Vt1[-1])

# Bounds
for R_v in [R1, R2]:
    opti.subject_to(R_v >= 1.0)
# Phase 1: total mass >= dry stage1 + full stage2
opti.subject_to(m1 >= (Mdry[0] + M0_stage[1]) / uM)
opti.subject_to(m1 <= Minit / uM)
# Phase 2: stage2 mass >= dry
opti.subject_to(m2 >= Mdry[1] / uM)
opti.subject_to(m2 <= M0_stage[1] / uM)

# Non-negative thrust (ascent trajectory)
opti.subject_to(Tr1 >= 0.0)
opti.subject_to(Tt1 >= 0.0)
opti.subject_to(Tr2 >= 0.0)
opti.subject_to(Tt2 >= 0.0)

# Thrust magnitude per stage
Tmax1_nd = Tmax_vals[0] / uF
Tmax2_nd = Tmax_vals[1] / uF
for i in range(N1):
    opti.subject_to(Tr1[i] ** 2 + Tt1[i] ** 2 <= Tmax1_nd**2)
for i in range(N2):
    opti.subject_to(Tr2[i] ** 2 + Tt2[i] ** 2 <= Tmax2_nd**2)

# Max G (simplified: thrust/mass bound)
for i in range(N1):
    opti.subject_to((Tr1[i] / m1[i]) ** 2 + (Tt1[i] / m1[i]) ** 2 <= a_limit_nd**2)
for i in range(N2):
    opti.subject_to((Tr2[i] / m2[i]) ** 2 + (Tt2[i] / m2[i]) ** 2 <= a_limit_nd**2)

opti.subject_to(ts >= 10.0 / uT)
opti.subject_to(tf >= ts + 10.0 / uT)

opti.minimize(-m2[-1])

# Initial guess
opti.set_initial(R1, np.linspace(1.0, 1.0 + 100e3 / uR, N1))
opti.set_initial(R2, np.linspace(1.0 + 100e3 / uR, Rtarget_nd, N2))
opti.set_initial(th1, np.linspace(0, np.deg2rad(5), N1))
opti.set_initial(th2, np.linspace(np.deg2rad(5), np.deg2rad(25), N2))
opti.set_initial(Vr1, np.linspace(0, 500 / uV, N1))
opti.set_initial(Vr2, np.linspace(500 / uV, 0, N2))
opti.set_initial(Vt1, np.linspace(0, Vtarget_nd * 0.3, N1))
opti.set_initial(Vt2, np.linspace(Vtarget_nd * 0.3, Vtarget_nd, N2))
opti.set_initial(m1, np.linspace(Minit / uM, (Mdry[0] + M0_stage[1]) / uM, N1))
opti.set_initial(m2, np.linspace(M0_stage[1] / uM, Mdry[1] / uM, N2))
opti.set_initial(Tr1, Tmax1_nd * 0.8 * np.ones(N1))
opti.set_initial(Tt1, Tmax1_nd * 0.2 * np.linspace(0, 1, N1))
opti.set_initial(Tr2, Tmax2_nd * 0.5 * np.linspace(1, 0, N2))
opti.set_initial(Tt2, Tmax2_nd * 0.5 * np.linspace(0, 1, N2))
opti.set_initial(ts, 150.0 / uT)
opti.set_initial(tf, 500.0 / uT)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 3000, "tol": 1e-8})
sol = opti.solve()

# Convert back
R_sol = np.concatenate([sol.value(R1), sol.value(R2)]) * uR
th_sol = np.concatenate([sol.value(th1), sol.value(th2)])
Vr_sol = np.concatenate([sol.value(Vr1), sol.value(Vr2)]) * uV
Vt_sol = np.concatenate([sol.value(Vt1), sol.value(Vt2)]) * uV
m_sol = np.concatenate([sol.value(m1), sol.value(m2)]) * uM
Tr_sol = np.concatenate([sol.value(Tr1), sol.value(Tr2)]) * uF
Tt_sol = np.concatenate([sol.value(Tt1), sol.value(Tt2)]) * uF
ts_s = sol.value(ts) * uT
tf_s = sol.value(tf) * uT

time1 = (tau1 + 1) / 2 * ts_s
time2 = ts_s + (tau2 + 1) / 2 * (tf_s - ts_s)
time = np.concatenate([time1, time2])

T_mag_sol = np.sqrt(Tr_sol**2 + Tt_sol**2)

# Post-process: drag, weight, acceleration
rho_s = rho0 * np.exp(-beta_atm * np.maximum(R_sol - Re, 0))
V_mag_sol = np.sqrt(Vr_sol**2 + Vt_sol**2)
# Per-stage Cd and A
Cd_arr = np.concatenate([np.full(N1, Cd_vals[0]), np.full(N2, Cd_vals[1])])
A_arr = np.concatenate([np.full(N1, A_vals[0]), np.full(N2, A_vals[1])])
Dr_sol = 0.5 * rho_s * Vr_sol * V_mag_sol * Cd_arr * A_arr
Dt_sol = 0.5 * rho_s * Vt_sol * V_mag_sol * Cd_arr * A_arr
D_mag_sol = np.sqrt(Dr_sol**2 + Dt_sol**2)
g_sol = GMe / R_sol**2
W_sol = m_sol * g_sol

a_r_sol = (Tr_sol - Dr_sol) / m_sol
a_t_sol = (Tt_sol - Dt_sol) / m_sol
a_mag_sol = np.sqrt(a_r_sol**2 + a_t_sol**2)

print(f"Final mass (2nd stage): {sol.value(m2)[-1] * uM:.2f} kg")
print(f"Stage sep time:         {ts_s:.2f} s")
print(f"Final time:             {tf_s:.2f} s")

fig, axes = plt.subplots(3, 2, figsize=(12, 10))
axes[0, 0].plot(time, (R_sol - Re) / 1000, "o-")
axes[0, 0].axvline(ts_s, color="k", alpha=0.5)
axes[0, 0].set_title("Altitude [km]")
axes[0, 0].grid(True)

axes[0, 1].plot(time, Vr_sol, "o-", label="Vr")
axes[0, 1].plot(time, Vt_sol, "o-", label="Vt")
axes[0, 1].axvline(ts_s, color="k", alpha=0.5)
axes[0, 1].set_title("Velocity [m/s]")
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(time, m_sol, "o-")
axes[1, 0].axvline(ts_s, color="k", alpha=0.5)
axes[1, 0].set_title("Mass [kg]")
axes[1, 0].grid(True)

axes[1, 1].plot(time, Tr_sol / 1000, "o-", label="Tr")
axes[1, 1].plot(time, Tt_sol / 1000, "s-", label="Tt")
axes[1, 1].plot(time, T_mag_sol / 1000, "D-", label="Thrust")
axes[1, 1].plot(time, Dr_sol / 1000, "^-", label="Dr")
axes[1, 1].plot(time, Dt_sol / 1000, "v-", label="Dt")
axes[1, 1].plot(time, W_sol / 1000, "x-", label="Weight")
axes[1, 1].axvline(ts_s, color="k", alpha=0.5)
axes[1, 1].set_title("Forces [kN]")
axes[1, 1].legend()
axes[1, 1].grid(True)

axes[2, 0].plot(time, a_mag_sol / g0, "o-")
axes[2, 0].axvline(ts_s, color="k", alpha=0.5)
axes[2, 0].set_title("Acceleration [G]")
axes[2, 0].set_xlabel("time [s]")
axes[2, 0].grid(True)

axes[2, 1].plot(th_sol * Re / 1000, (R_sol - Re) / 1000, "o-")
axes[2, 1].set_title("Flight Trajectory")
axes[2, 1].set_xlabel("Downrange [km]")
axes[2, 1].set_ylabel("Altitude [km]")
axes[2, 1].grid(True)
plt.tight_layout()
plt.savefig("output/09_rocket_ascent_polar_tsto.png")
