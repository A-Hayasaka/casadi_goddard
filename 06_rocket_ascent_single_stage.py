"""Single-stage rocket ascent - maximize altitude with real units.

All opti variables are non-dimensionalized for numerical stability.
"""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

from lgl import differentiation_matrix, lgl_nodes_weights

# Constants
GMe = 3.986004418e14  # m^3/s^2
Re = 6371.0e3  # m
g0_const = 9.80665  # m/s^2

# Rocket
M0 = 5000.0  # kg
Mc_frac = 0.4
Cd = 0.2
area = 10.0  # m^2
Isp = 300.0  # s
max_thrust_ratio = 2.0
T_max_N = max_thrust_ratio * M0 * g0_const
Mf = M0 * Mc_frac

# Atmosphere
beta_atm = 1 / 8500.0
rho0 = 1.225

# Scaling units
uR = Re
uV = np.sqrt(GMe / Re)
uM = M0
uT = uR / uV  # time
uF = uM * uV / uT  # force = M*V/T = M*V^2/R

# Non-dimensional parameters
Re_nd = Re / uR  # = 1
g0_nd = g0_const * uT / uV  # g0 in scaled units
Isp_nd = Isp / uT
T_max_nd = T_max_N / uF
Mf_nd = Mf / uM
beta_nd = beta_atm * uR
rho0_Cd_A_nd = 0.5 * rho0 * Cd * area * uR / uM  # rho*Cd*A*uR/(2*uM)

N = 50
tau, w = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

opti = ca.Opti()
# All variables are non-dimensional
R = opti.variable(N)  # R/uR
v = opti.variable(N)  # v/uV
m = opti.variable(N)  # m/uM
T = opti.variable(N)  # T/uF
tf = opti.variable()  # tf/uT

hs = tf / 2.0

for i in range(N):
    h_alt = ca.fmax(R[i] - Re_nd, 0.0) * uR  # altitude in meters
    rho_i = rho0 * ca.exp(-beta_atm * h_alt)
    drag_nd = 0.5 * rho_i * (v[i] * uV) ** 2 * Cd * area / uF
    g_nd = (Re_nd / R[i]) ** 2  # = (Re/R)^2 in nd, gravity = g_nd * g0_nd

    opti.subject_to(ca.mtimes(D_ca[i, :], R) == hs * v[i])
    opti.subject_to(ca.mtimes(D_ca[i, :], v) == hs * ((T[i] - drag_nd) / m[i] - g_nd))
    opti.subject_to(ca.mtimes(D_ca[i, :], m) == hs * (-T[i] / (g0_nd * Isp_nd)))

# Boundary conditions (non-dimensional)
opti.subject_to(R[0] == Re / uR)
opti.subject_to(v[0] == 0.0)
opti.subject_to(m[0] == M0 / uM)
opti.subject_to(v[-1] == 0.0)
opti.subject_to(m[-1] == Mf / uM)

# Bounds
opti.subject_to(R >= Re / uR)
opti.subject_to(v >= 0.0)
opti.subject_to(m >= Mf / uM)
opti.subject_to(m <= M0 / uM)
opti.subject_to(T >= 0.0)
opti.subject_to(T <= T_max_nd)
opti.subject_to(tf >= 10.0 / uT)

# Objective: maximize final altitude
opti.minimize(-R[-1])

# Initial guess
opti.set_initial(R, np.linspace(1.0, 1.0 + 50e3 / uR, N))
opti.set_initial(v, np.zeros(N))
opti.set_initial(m, np.linspace(1.0, Mf_nd, N))
opti.set_initial(T, T_max_nd * np.linspace(1, 0, N))
opti.set_initial(tf, 600.0 / uT)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 500, "tol": 1e-12})
sol = opti.solve()

# Extract and convert back to physical units
R_sol = sol.value(R) * uR
v_sol = sol.value(v) * uV
m_sol = sol.value(m) * uM
T_sol = sol.value(T) * uF
tf_sol = sol.value(tf) * uT
time = (tau + 1) / 2 * tf_sol

alt_sol = (R_sol - Re) / 1000
rho_sol = rho0 * np.exp(-beta_atm * np.maximum(R_sol - Re, 0))
drag_sol = 0.5 * rho_sol * v_sol**2 * Cd * area
g_sol = GMe / R_sol**2

print(f"Max altitude: {alt_sol[-1]:.2f} km")
print(f"Final time:   {tf_sol:.2f} s")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(time, alt_sol, "o-")
axes[0, 0].set_title("Altitude")
axes[0, 0].set_ylabel("Altitude [km]")
axes[0, 0].grid(True)

axes[0, 1].plot(time, v_sol, "o-")
axes[0, 1].set_title("Velocity")
axes[0, 1].set_ylabel("Velocity [m/s]")
axes[0, 1].grid(True)

axes[1, 0].plot(time, m_sol, "o-")
axes[1, 0].set_title("Mass")
axes[1, 0].set_xlabel("time [s]")
axes[1, 0].set_ylabel("Mass [kg]")
axes[1, 0].grid(True)

axes[1, 1].plot(time, T_sol / 1000, "o-", label="Thrust")
axes[1, 1].plot(time, drag_sol / 1000, "o-", label="Drag")
axes[1, 1].plot(time, m_sol * g_sol / 1000, "o-", label="Gravity")
axes[1, 1].set_title("Forces")
axes[1, 1].set_xlabel("time [s]")
axes[1, 1].set_ylabel("[kN]")
axes[1, 1].legend()
axes[1, 1].grid(True)
plt.tight_layout()
plt.savefig("output/06_rocket_ascent_single.png")
