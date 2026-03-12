"""Polar SSTO - maximize final mass to 400 km orbit.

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

# Rocket
M0 = 100000.0
Mp = M0 * 0.99
Cd_val = 0.6
A = 4.0
Isp = 300.0
Tmax = M0 * g0 * 1.5
MaxG = 8.0
Htarget = 400.0e3
Rtarget = Re + Htarget
Vtarget = np.sqrt(GMe / Rtarget)

beta_atm = 1 / 8500.0
rho0 = 1.225

# Scaling
uR = Re
uV = np.sqrt(GMe / Re)
uM = M0
uT = uR / uV
uF = uM * uV / uT

# Non-dimensional constants
g0_nd = g0 * uT / uV
Isp_nd = Isp / uT
Tmax_nd = Tmax / uF
Rtarget_nd = Rtarget / uR
Vtarget_nd = Vtarget / uV

N = 30
tau, w = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

opti = ca.Opti()
R = opti.variable(N)  # R/uR
theta = opti.variable(N)  # angle (already O(1))
Vr = opti.variable(N)  # Vr/uV
Vt = opti.variable(N)  # Vt/uV
m = opti.variable(N)  # m/uM
Tr = opti.variable(N)  # Tr/uF
Tt = opti.variable(N)  # Tt/uF
tf = opti.variable()  # tf/uT

hs = tf / 2.0

for i in range(N):
    h_alt = ca.fmax(R[i] - 1.0, 0.0) * uR  # altitude in m
    rho_i = rho0 * ca.exp(-beta_atm * h_alt)
    V_mag_phys = uV * ca.sqrt(Vr[i] ** 2 + Vt[i] ** 2 + 1e-16)
    Dr_nd = 0.5 * rho_i * V_mag_phys * (Vr[i] * uV) * Cd_val * A / uF
    Dt_nd = 0.5 * rho_i * V_mag_phys * (Vt[i] * uV) * Cd_val * A / uF
    g_nd = (1.0 / R[i]) ** 2  # gravity in nd (= GMe/(R*uR)^2 * uT/uV = (Re/R)^2)
    T_mag = ca.sqrt(Tr[i] ** 2 + Tt[i] ** 2 + 1e-16)

    opti.subject_to(ca.mtimes(D_ca[i, :], R) == hs * Vr[i])
    opti.subject_to(ca.mtimes(D_ca[i, :], theta) == hs * Vt[i] / R[i])
    opti.subject_to(
        ca.mtimes(D_ca[i, :], Vr)
        == hs * (Tr[i] / m[i] - Dr_nd / m[i] - g_nd + Vt[i] ** 2 / R[i])
    )
    opti.subject_to(
        ca.mtimes(D_ca[i, :], Vt)
        == hs * (Tt[i] / m[i] - Dt_nd / m[i] - Vr[i] * Vt[i] / R[i])
    )
    opti.subject_to(ca.mtimes(D_ca[i, :], m) == hs * (-T_mag / (g0_nd * Isp_nd)))

# Boundary conditions
opti.subject_to(R[0] == 1.0)
opti.subject_to(theta[0] == 0.0)
opti.subject_to(Vr[0] == 0.0)
opti.subject_to(Vt[0] == 0.0)
opti.subject_to(m[0] == 1.0)
opti.subject_to(R[-1] == Rtarget_nd)
opti.subject_to(Vr[-1] == 0.0)
opti.subject_to(Vt[-1] == Vtarget_nd)

# Bounds
opti.subject_to(R >= 1.0)
opti.subject_to(m[1:] >= (M0 - Mp) / uM)
opti.subject_to(m <= 1.0)
opti.subject_to(Tr >= 0.0)
opti.subject_to(Tt >= 0.0)

# Thrust magnitude
for i in range(N):
    opti.subject_to(Tr[i] ** 2 + Tt[i] ** 2 <= Tmax_nd**2)

# Max acceleration constraint (simplified: thrust/mass bound)
a_limit_nd = MaxG * g0 * uT / uV
for i in range(N):
    opti.subject_to((Tr[i] / m[i]) ** 2 + (Tt[i] / m[i]) ** 2 <= a_limit_nd**2)

opti.subject_to(tf >= 10.0 / uT)

opti.minimize(-m[-1])

# Initial guess
opti.set_initial(R, np.linspace(1.0, Rtarget_nd, N))
opti.set_initial(theta, np.linspace(0, np.deg2rad(25), N))
opti.set_initial(Vr, np.linspace(0, 0, N))
opti.set_initial(Vt, np.linspace(0, Vtarget_nd, N))
opti.set_initial(m, np.linspace(1.0, (M0 - Mp) / uM, N))
opti.set_initial(Tr, Tmax_nd / 2 * np.linspace(1, 0, N))
opti.set_initial(Tt, Tmax_nd / 2 * np.linspace(1, 0, N))
opti.set_initial(tf, 200.0 / uT)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 2000, "tol": 1e-8})
sol = opti.solve()

# Convert back to physical
R_s = sol.value(R) * uR
theta_s = sol.value(theta)
Vr_s = sol.value(Vr) * uV
Vt_s = sol.value(Vt) * uV
m_s = sol.value(m) * uM
Tr_s = sol.value(Tr) * uF
Tt_s = sol.value(Tt) * uF
tf_s = sol.value(tf) * uT
time = (tau + 1) / 2 * tf_s

T_mag_s = np.sqrt(Tr_s**2 + Tt_s**2)
rho_s = rho0 * np.exp(-beta_atm * np.maximum(R_s - Re, 0))
V_mag_s = np.sqrt(Vr_s**2 + Vt_s**2)
Dr_s = 0.5 * rho_s * Vr_s * V_mag_s * Cd_val * A
Dt_s = 0.5 * rho_s * Vt_s * V_mag_s * Cd_val * A
g_s = g0 * (Re / R_s) ** 2

a_r_s = (Tr_s - Dr_s) / m_s
a_t_s = (Tt_s - Dt_s) / m_s
a_mag_s = np.sqrt(a_r_s**2 + a_t_s**2)

print(f"Final mass:   {m_s[-1]:.2f} kg")
print(f"Final time:   {tf_s:.2f} s")

D_mag_s = np.sqrt(Dr_s**2 + Dt_s**2)

fig, axes = plt.subplots(3, 2, figsize=(12, 10))
axes[0, 0].plot(time, (R_s - Re) / 1000, "o-")
axes[0, 0].set_title("Altitude [km]")
axes[0, 0].grid(True)

axes[0, 1].plot(time, Vr_s, "o-", label="Vr")
axes[0, 1].plot(time, Vt_s, "o-", label="Vt")
axes[0, 1].set_title("Velocity [m/s]")
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(time, m_s, "o-")
axes[1, 0].set_title("Mass [kg]")
axes[1, 0].grid(True)

axes[1, 1].plot(time, Tr_s / 1000, "o-", label="Tr")
axes[1, 1].plot(time, Tt_s / 1000, "s-", label="Tt")
axes[1, 1].plot(time, T_mag_s / 1000, "D-", label="Thrust")
axes[1, 1].plot(time, Dr_s / 1000, "^-", label="Dr")
axes[1, 1].plot(time, Dt_s / 1000, "v-", label="Dt")
axes[1, 1].plot(time, m_s * g_s / 1000, "x-", label="Weight")
axes[1, 1].set_title("Forces [kN]")
axes[1, 1].legend()
axes[1, 1].grid(True)

axes[2, 0].plot(time, a_mag_s / g0, "o-")
axes[2, 0].set_title("Acceleration [G]")
axes[2, 0].set_xlabel("time [s]")
axes[2, 0].grid(True)

axes[2, 1].plot(theta_s * Re / 1000, (R_s - Re) / 1000, "o-")
axes[2, 1].set_title("Flight Trajectory")
axes[2, 1].set_xlabel("Downrange [km]")
axes[2, 1].set_ylabel("Altitude [km]")
axes[2, 1].grid(True)
plt.tight_layout()
plt.savefig("output/08_rocket_ascent_polar_ssto.png")
