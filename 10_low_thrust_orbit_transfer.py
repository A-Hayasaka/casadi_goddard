"""Low-thrust orbit transfer - fuel optimal (minimize total thrust)."""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, interpolate

from lgl import differentiation_matrix, lgl_nodes_weights

# Parameters
u_max = 0.01
r0, vr0, vt0 = 1.0, 0.0, 1.0
rf, vrf, vtf = 4.0, 0.0, 0.5
tf_max = 55.0

N = 100
tau, w_quad = lgl_nodes_weights(N)
D = differentiation_matrix(tau)
D_ca = ca.DM(D)

opti = ca.Opti()
r = opti.variable(N)
vr = opti.variable(N)
vt = opti.variable(N)
ur1 = opti.variable(N)  # positive radial thrust
ur2 = opti.variable(N)  # negative radial thrust
ut1 = opti.variable(N)  # positive tangential thrust
ut2 = opti.variable(N)  # negative tangential thrust
tf = opti.variable()

hs = tf / 2.0

for i in range(N):
    opti.subject_to(ca.mtimes(D_ca[i, :], r) == hs * vr[i])
    opti.subject_to(
        ca.mtimes(D_ca[i, :], vr)
        == hs * (vt[i] ** 2 / r[i] - 1 / r[i] ** 2 + (ur1[i] - ur2[i]))
    )
    opti.subject_to(
        ca.mtimes(D_ca[i, :], vt) == hs * (-vr[i] * vt[i] / r[i] + (ut1[i] - ut2[i]))
    )

# Boundary conditions
opti.subject_to(r[0] == r0)
opti.subject_to(vr[0] == vr0)
opti.subject_to(vt[0] == vt0)
opti.subject_to(r[-1] == rf)
opti.subject_to(vr[-1] == vrf)
opti.subject_to(vt[-1] == vtf)

# Bounds
opti.subject_to(r >= r0)
opti.subject_to(r <= rf)
for u_var in [ur1, ur2, ut1, ut2]:
    opti.subject_to(u_var >= 0.0)
    opti.subject_to(u_var <= u_max)
opti.subject_to(tf >= 0.0)
opti.subject_to(tf <= tf_max)

# Running cost: minimize integral of total thrust
# Using Gauss-Lobatto quadrature: integral ≈ (tf/2) * sum(w * f)
running = 0
for i in range(N):
    running += w_quad[i] * (ur1[i] + ur2[i] + ut1[i] + ut2[i])
opti.minimize(hs * running)

# Initial guess
opti.set_initial(r, np.linspace(r0, rf, N))
opti.set_initial(vr, np.linspace(vr0, vrf, N))
opti.set_initial(vt, np.linspace(vt0, vtf, N))
opti.set_initial(ur1, u_max * np.ones(N))
opti.set_initial(ut1, u_max * np.ones(N))
opti.set_initial(tf, 10.0)

opti.solver("ipopt", {}, {"print_level": 5, "max_iter": 1000, "tol": 1e-12})
sol = opti.solve()

r_sol = sol.value(r)
vr_sol = sol.value(vr)
vt_sol = sol.value(vt)
ur1_sol = sol.value(ur1)
ur2_sol = sol.value(ur2)
ut1_sol = sol.value(ut1)
ut2_sol = sol.value(ut2)
tf_sol = sol.value(tf)
time = (tau + 1) / 2 * tf_sol

print(f"Final time: {tf_sol:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(time, r_sol, "o-")
axes[0, 0].set_ylabel("r [-]")
axes[0, 0].set_title("Orbital radius")
axes[0, 0].grid(True)

axes[0, 1].plot(time, vr_sol, "o-", label="vr")
axes[0, 1].plot(time, vt_sol, "o-", label="vt")
axes[0, 1].set_ylabel("velocity [-]")
axes[0, 1].set_title("Velocity")
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(time, ur1_sol - ur2_sol, "o-", label="ur")
axes[1, 0].plot(time, ut1_sol - ut2_sol, "o-", label="ut")
axes[1, 0].set_xlabel("time [-]")
axes[1, 0].set_ylabel("thrust [-]")
axes[1, 0].set_title("Net thrust")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Compute orbit trajectory
theta = integrate.cumulative_trapezoid(vt_sol / r_sol, time, initial=0)
theta_f = interpolate.interp1d(time, theta)
r_f = interpolate.interp1d(time, r_sol)
time_fine = np.linspace(time[0], time[-1], 1000)
r_fine = r_f(time_fine)
theta_fine = theta_f(time_fine)

ax = axes[1, 1]
ax.plot(r_fine * np.cos(theta_fine), r_fine * np.sin(theta_fine))
circle0 = plt.Circle((0, 0), r0, ls="--", fill=False)
circlef = plt.Circle((0, 0), rf, ls="--", fill=False)
ax.add_patch(circle0)
ax.add_patch(circlef)
ax.set_aspect("equal")
ax.set_title("Orbit transfer trajectory")
ax.grid(True)
ax.set_xlim(-rf - 0.5, rf + 0.5)
ax.set_ylim(-rf - 0.5, rf + 0.5)

plt.tight_layout()
plt.savefig("output/10_low_thrust_orbit_transfer.png")
