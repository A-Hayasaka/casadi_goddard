"""Polar TSTO Taiki - realistic two-stage rocket optimization.

Uses US Standard Atmosphere 1976 and Mach-dependent drag coefficient.
CasADi interpolant for symbolic table lookups.
All opti variables are non-dimensionalized.
"""

import os

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from lgl import differentiation_matrix, lgl_nodes_weights

# ============================================================
# Load data tables
# ============================================================
data_dir = "11_data"
stdAtmo = np.loadtxt(
    os.path.join(data_dir, "US_standard_atmosphere.csv"), delimiter=",", skiprows=2
)
std_alt = stdAtmo[:, 0] * 1000.0  # km -> m
std_press = stdAtmo[:, 2]  # Pa
std_dens = stdAtmo[:, 3]  # kg/m^3
std_sound = stdAtmo[:, 4]  # m/s

CdLog = np.loadtxt(os.path.join(data_dir, "Cd.csv"), delimiter=",", skiprows=1)
cd_mach = CdLog[:, 0]
cd_vals = CdLog[:, 1]

# Build CasADi interpolants (bspline for smooth derivatives)
alt_grid = std_alt.tolist()
press_interp = ca.interpolant("press", "bspline", [alt_grid], std_press)
dens_interp = ca.interpolant("dens", "bspline", [alt_grid], std_dens)
sound_interp = ca.interpolant("sound", "bspline", [alt_grid], std_sound)
cd_interp = ca.interpolant("cd", "bspline", [cd_mach.tolist()], cd_vals)

# ============================================================
# Constants
# ============================================================
GMe = 3.986004418e14
Re = 6371.0e3
g0 = 9.80665

# Target
Htarget = 561.0e3
Rtarget = Re + Htarget
Vtarget = np.sqrt(GMe / Rtarget)

# Launch site (Taiki)
lat_taiki = 42.506167
Vt_equator = 1674.36  # km/h
Vt_taiki = Vt_equator * np.cos(np.radians(lat_taiki)) * 1000.0 / 3600.0
inclination = 96.7
V0 = Vt_taiki * np.cos(np.radians(-inclination))
H0 = 10.0

# Structure
Mdry = [1300.0, 220.0]
beta_struct = [10.0, 15.0]
Mpayload = 100.0
M0_stage = [Mdry[0] / beta_struct[0] * 100.0, Mdry[1] / beta_struct[1] * 100.0]
Mp = [M0_stage[0] - Mdry[0], M0_stage[1] - Mdry[1]]
M0_stage[1] += Mpayload
Minit = M0_stage[0] + M0_stage[1]

d = [1.8, 1.8]
A_vals = [0.25 * d[0] ** 2 * np.pi, 0.25 * d[1] ** 2 * np.pi]

# Engine
Cluster = 9
Isp_vals = [261.0, 322.0]
dth = [53.9, 53.9]  # mm
Ath = [0.25 * (dth[i] / 1000.0) ** 2 * np.pi for i in range(2)]
AR = [20.0, 140.0]
Ae = [Ath[0] * AR[0] * Cluster, Ath[1] * AR[1]]
ThrustMax = [33.3 * g0 * 1000.0, 4.2 * g0 * 1000.0]  # N
refMdot = [ThrustMax[i] / (Isp_vals[i] * g0) for i in range(2)]

MaxQ = 500000.0
MaxG = 20.0

# Pressures for Isp correction
press_H0 = float(std_press[0])  # ~101325 Pa at sea level

# ============================================================
# Scaling
# ============================================================
uR = Re
uV = np.sqrt(GMe / Re)
uM = Minit
uT = uR / uV
uF = uM * uV / uT

g0_nd = g0 * uT / uV
Rtarget_nd = Rtarget / uR
Vtarget_nd = Vtarget / uV
V0_nd = V0 / uV
Tmax1_nd = ThrustMax[0] / uF
Tmax2_nd = ThrustMax[1] / uF
a_limit_nd = MaxG * g0 * uT / uV

# ============================================================
# Pseudospectral setup
# ============================================================
N1, N2 = 20, 30
tau1, _ = lgl_nodes_weights(N1)
tau2, _ = lgl_nodes_weights(N2)
D1_ca = ca.DM(differentiation_matrix(tau1))
D2_ca = ca.DM(differentiation_matrix(tau2))

opti = ca.Opti()

# Phase 1 (nd) - m1 = total vehicle mass
R1 = opti.variable(N1)
th1 = opti.variable(N1)
Vr1 = opti.variable(N1)
Vt1 = opti.variable(N1)
m1 = opti.variable(N1)
Tr1 = opti.variable(N1)
Tt1 = opti.variable(N1)
ts = opti.variable()

# Phase 2 (nd) - m2 = stage 2 mass only
R2 = opti.variable(N2)
th2 = opti.variable(N2)
Vr2 = opti.variable(N2)
Vt2 = opti.variable(N2)
m2 = opti.variable(N2)
Tr2 = opti.variable(N2)
Tt2 = opti.variable(N2)
tf = opti.variable()


def add_dynamics(D_mat, Ni, R_v, th_v, Vr_v, Vt_v, m_v, Tr_v, Tt_v, h_scale, section):
    """Add collocation dynamics constraints for one phase.
    All state variables are non-dimensional; atmosphere lookups use physical units.
    """
    for i in range(Ni):
        # Convert nd radius to physical altitude for table lookups
        h_alt_m = ca.fmax(R_v[i] - 1.0, 0.0) * uR
        h_clamped = ca.fmin(h_alt_m, std_alt[-1])

        rho_i = dens_interp(h_clamped)
        a_sound = sound_interp(h_clamped)
        p_alt = press_interp(h_clamped)

        # Physical velocity magnitude for drag and Mach
        V_mag_phys = uV * ca.sqrt(Vr_v[i] ** 2 + Vt_v[i] ** 2 + 1e-16)
        Mach_i = V_mag_phys / a_sound
        Mach_clamped = ca.fmax(ca.fmin(Mach_i, cd_mach[-1]), cd_mach[0])
        Cd_i = cd_interp(Mach_clamped)

        # Drag in nd
        Dr_nd = 0.5 * rho_i * V_mag_phys * (Vr_v[i] * uV) * Cd_i * A_vals[section] / uF
        Dt_nd = 0.5 * rho_i * V_mag_phys * (Vt_v[i] * uV) * Cd_i * A_vals[section] / uF

        # Gravity in nd
        g_nd = (1.0 / R_v[i]) ** 2

        # Isp correction for altitude
        if section == 0:
            dThrust = (press_H0 - p_alt) * Ae[0]
        else:
            dThrust = p_alt * Ae[1]
        Isp_i = Isp_vals[section] + dThrust / (refMdot[section] * g0)
        Isp_nd = Isp_i / uT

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

add_dynamics(D1_ca, N1, R1, th1, Vr1, Vt1, m1, Tr1, Tt1, hs1, 0)
add_dynamics(D2_ca, N2, R2, th2, Vr2, Vt2, m2, Tr2, Tt2, hs2, 1)

# ============================================================
# Boundary conditions (nd)
# ============================================================
opti.subject_to(R1[0] == (Re + H0) / uR)
opti.subject_to(th1[0] == 0.0)
opti.subject_to(Vr1[0] == 0.0)
opti.subject_to(Vt1[0] == V0_nd)
opti.subject_to(m1[0] == Minit / uM)

# Knotting
opti.subject_to(m2[0] == M0_stage[1] / uM)
opti.subject_to(R2[0] == R1[-1])
opti.subject_to(th2[0] == th1[-1])
opti.subject_to(Vr2[0] == Vr1[-1])
opti.subject_to(Vt2[0] == Vt1[-1])

# Terminal
opti.subject_to(R2[-1] == Rtarget_nd)
opti.subject_to(Vr2[-1] == 0.0)
opti.subject_to(Vt2[-1] == Vtarget_nd)

# ============================================================
# Bounds (nd)
# ============================================================
for R_v in [R1, R2]:
    opti.subject_to(R_v >= 1.0)
opti.subject_to(m1 >= (Mdry[0] + M0_stage[1]) / uM)
opti.subject_to(m1 <= Minit / uM)
opti.subject_to(m2 >= Mdry[1] / uM)
opti.subject_to(m2 <= M0_stage[1] / uM)

# Non-negative thrust
opti.subject_to(Tr1 >= 0.0)
opti.subject_to(Tt1 >= 0.0)
opti.subject_to(Tr2 >= 0.0)
opti.subject_to(Tt2 >= 0.0)

# Thrust magnitude upper bounds (nd)
for i in range(N1):
    opti.subject_to(Tr1[i] ** 2 + Tt1[i] ** 2 <= Tmax1_nd**2)
for i in range(N2):
    opti.subject_to(Tr2[i] ** 2 + Tt2[i] ** 2 <= Tmax2_nd**2)

# Dynamic pressure (nd constraint: q <= MaxQ, where q = 0.5*rho*V^2)
for i in range(N1):
    h_alt_m = ca.fmax(ca.fmin(R1[i] - 1.0, std_alt[-1] / uR), 0.0) * uR
    rho_i = dens_interp(h_alt_m)
    V2_phys = uV**2 * (Vr1[i] ** 2 + Vt1[i] ** 2)
    opti.subject_to(0.5 * rho_i * V2_phys <= MaxQ)
for i in range(N2):
    h_alt_m = ca.fmax(ca.fmin(R2[i] - 1.0, std_alt[-1] / uR), 0.0) * uR
    rho_i = dens_interp(h_alt_m)
    V2_phys = uV**2 * (Vr2[i] ** 2 + Vt2[i] ** 2)
    opti.subject_to(0.5 * rho_i * V2_phys <= MaxQ)

# Max G (simplified: thrust/mass)
for i in range(N1):
    opti.subject_to((Tr1[i] / m1[i]) ** 2 + (Tt1[i] / m1[i]) ** 2 <= a_limit_nd**2)
for i in range(N2):
    opti.subject_to((Tr2[i] / m2[i]) ** 2 + (Tt2[i] / m2[i]) ** 2 <= a_limit_nd**2)

opti.subject_to(ts >= 10.0 / uT)
opti.subject_to(tf >= ts + 10.0 / uT)

# ============================================================
# Objective: maximize 2nd stage final mass
# ============================================================
opti.minimize(-m2[-1])

# ============================================================
# Initial guess (nd)
# ============================================================
# Realistic timing: stage 1 burns ~92s, stage 2 burns ~96s
opti.set_initial(R1, np.linspace(1.0, 1.0 + 30e3 / uR, N1))
opti.set_initial(R2, np.linspace(1.0 + 30e3 / uR, Rtarget_nd, N2))
opti.set_initial(th1, np.linspace(0, np.deg2rad(2), N1))
opti.set_initial(th2, np.linspace(np.deg2rad(2), np.deg2rad(15), N2))
opti.set_initial(Vr1, np.linspace(0, 500 / uV, N1))
opti.set_initial(Vr2, np.linspace(500 / uV, 0, N2))
opti.set_initial(Vt1, np.linspace(abs(V0_nd), Vtarget_nd * 0.4, N1))
opti.set_initial(Vt2, np.linspace(Vtarget_nd * 0.4, Vtarget_nd, N2))
opti.set_initial(m1, np.linspace(Minit / uM, (Mdry[0] + M0_stage[1]) / uM, N1))
opti.set_initial(m2, np.linspace(M0_stage[1] / uM, Mdry[1] / uM, N2))
opti.set_initial(Tr1, Tmax1_nd * 0.8 * np.ones(N1))
opti.set_initial(Tt1, Tmax1_nd * 0.3 * np.linspace(0, 1, N1))
opti.set_initial(Tr2, Tmax2_nd * 0.3 * np.linspace(1, 0, N2))
opti.set_initial(Tt2, Tmax2_nd * 0.7 * np.ones(N2))
opti.set_initial(ts, 90.0 / uT)
opti.set_initial(tf, 190.0 / uT)

# ============================================================
# Solve
# ============================================================
opti.solver(
    "ipopt",
    {},
    {
        "print_level": 5,
        "max_iter": 10000,
        "tol": 1e-6,
        "acceptable_tol": 1e-4,
        "acceptable_iter": 10,
        "mu_strategy": "adaptive",
    },
)
sol = opti.solve()

# ============================================================
# Post-process
# ============================================================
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
mf = sol.value(m2)[-1] * uM
print(f"Final mass (2nd stage): {mf:.2f} kg")
print(f"Payload:                {mf - Mdry[1]:.2f} kg")
print(f"MECO time:              {ts_s:.2f} s")
print(f"Final time:             {tf_s:.2f} s")

# ============================================================
# Visualization
# ============================================================
fig, axes = plt.subplots(3, 2, figsize=(14, 10))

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
axes[1, 1].plot(time, Tt_sol / 1000, "o-", label="Tt")
axes[1, 1].plot(time, T_mag_sol / 1000, "o-", label="|T|")
axes[1, 1].axvline(ts_s, color="k", alpha=0.5)
axes[1, 1].set_title("Thrust [kN]")
axes[1, 1].legend()
axes[1, 1].grid(True)

axes[2, 0].plot(th_sol * Re / 1000, (R_sol - Re) / 1000, "o-")
axes[2, 0].set_title("Flight trajectory")
axes[2, 0].set_xlabel("Downrange [km]")
axes[2, 0].set_ylabel("Altitude [km]")
axes[2, 0].grid(True)

# Dynamic pressure

dens_np = interp1d(std_alt, std_dens, bounds_error=False, fill_value=(std_dens[0], 0.0))
rho_s = dens_np(np.maximum(R_sol - Re, 0.0))
q_sol = 0.5 * rho_s * (Vr_sol**2 + Vt_sol**2)
axes[2, 1].plot(time, q_sol / 1000, "o-")
axes[2, 1].axvline(ts_s, color="k", alpha=0.5)
axes[2, 1].set_title("Dynamic Pressure [kPa]")
axes[2, 1].set_xlabel("time [s]")
axes[2, 1].grid(True)

plt.tight_layout()
plt.savefig("output/11_polar_tsto_taiki.png")
