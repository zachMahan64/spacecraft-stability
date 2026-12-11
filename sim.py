"""Plot the body-frame angular velocities w1, w2, w3 over time for a rigid body.

Given an inertia matrix I (any body frame), we
  1. symmetrize I and diagonalize it (Real Spectral Theorem) -> J = diag(J1<=J2<=J3),
  2. integrate Euler's equations in the principal frame,
         J w' + w x (J w) = M,   with M = 0 (torque free) or M = -k w (damping),
  3. start near steady spin about each principal axis, w0 = Omega e_i + eps * (others),
  4. plot w1, w2, w3 vs t, one panel per axis.

Usage examples
    python sim.py                          # PBJ (2U CubeSat) inertia from the paper
    python sim.py --preset pbj-arm         # PBJ with an illustrative deployed arm
    python sim.py --inertia "1 0 0  0 2 0  0 0 3" --omega 1 --tend 60
    python sim.py --preset pbj-arm --damping 1e-3
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# PBJ inertia matrix as written in the paper (kg m^2).
PBJ = np.array([
    [1.762674e-2, 2.11798202e-11, 9.29691286e-7],
    [0.0,         1.762674e-2,    9.29691286e-7],
    [9.29691286e-7, 9.29691286e-7, 6.60509e-3],
])

# Illustrative only: PBJ plus a point tip mass m on a boom of length r along body x.
# A point mass at (r, 0, 0) adds m r^2 to I_yy and I_zz. (Ignores the small CoM shift.)
_ARM_M, _ARM_R = 0.1, 0.15  # kg, m
PBJ_ARM = PBJ + np.diag([0.0, _ARM_M * _ARM_R**2, _ARM_M * _ARM_R**2])

PRESETS = {"pbj": PBJ, "pbj-arm": PBJ_ARM}

# Categorical slots 1-3 (blue, orange, aqua), fixed order: w1, w2, w3.
COLORS = ["#257de0", "#f47230", "#00b894"]


def principal_frame(I):
    """Return (J, R): principal moments J (ascending) and R whose columns are principal axes."""
    I = np.asarray(I, dtype=float)
    asym = np.max(np.abs(I - I.T))
    if asym > 0:
        print(f"note: inertia matrix not symmetric (max |I - I^T| = {asym:.3g}); using (I + I^T)/2")
    I = 0.5 * (I + I.T)
    J, R = np.linalg.eigh(I)  # eigh sorts eigenvalues ascending
    if np.any(J <= 0):
        raise ValueError(f"inertia matrix must be positive definite, got eigenvalues {J}")
    return J, R


def euler_rhs(J, k=0.0):
    """Right-hand side w' = J^{-1} (M - w x J w), with M = -k w."""
    J = np.asarray(J, dtype=float)

    def f(t, w):
        return (-k * w - np.cross(w, J * w)) / J

    return f


def simulate(J, w0, t_end, k=0.0, n=4000):
    t_eval = np.linspace(0.0, t_end, n)
    sol = solve_ivp(euler_rhs(J, k), (0.0, t_end), w0, method="DOP853",
                    t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y


def conserved(J, w):
    """Angular momentum squared |Jw|^2 and kinetic energy (1/2) w.Jw along a trajectory."""
    Jw = J[:, None] * w
    return np.sum(Jw**2, axis=0), 0.5 * np.sum(w * Jw, axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="pbj")
    p.add_argument("--inertia", help="9 numbers, row-major (overrides --preset)")
    p.add_argument("--omega", type=float, default=1.0, help="nominal spin rate Omega, rad/s")
    p.add_argument("--eps", type=float, default=1e-3, help="perturbation on the other two axes, rad/s")
    p.add_argument("--tend", type=float, default=120.0, help="simulation length, s")
    p.add_argument("--damping", type=float, default=0.0, help="gain k in M = -k w (N m s)")
    p.add_argument("--out", default="omega_vs_t.png")
    args = p.parse_args()

    I = np.array(args.inertia.split(), dtype=float).reshape(3, 3) if args.inertia else PRESETS[args.preset]
    J, R = principal_frame(I)
    print("principal moments J1 <= J2 <= J3 (kg m^2):", J)
    print("principal axes (columns, in the original body frame):\n", R)

    a = (J[1] - J[2]) / J[0]
    c = (J[0] - J[1]) / J[2]
    rate = np.sqrt(a * c) * abs(args.omega)
    print(f"intermediate-axis growth rate sqrt(ac)|Omega| = {rate:.4g} 1/s"
          + (f"  (e-folding time {1 / rate:.3g} s)" if rate > 0 else ""))

    names = ["minor axis (e1)", "intermediate axis (e2)", "major axis (e3)"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)

    for i, ax in enumerate(axes):
        w0 = np.full(3, args.eps)
        w0[i] = args.omega
        t, w = simulate(J, w0, args.tend, k=args.damping)

        H2, T = conserved(J, w)
        print(f"spin near {names[i]}: rel. drift |Jw|^2 = {np.ptp(H2) / H2[0]:.2e}, "
              f"energy = {np.ptp(T) / T[0]:.2e}" + ("  (damped: not conserved)" if args.damping else ""))

        for j in range(3):
            ax.plot(t, w[j], color=COLORS[j], lw=2, label=rf"$\omega_{j + 1}$")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(rf"Spin near {names[i]}:  $\omega_0 = {args.omega:g}\,e_{i + 1}$ + {args.eps:g} on other axes",
                     fontsize=10, loc="left")
        ax.set_ylabel("rad/s")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[0].legend(loc="upper right", ncol=3, frameon=False)
    axes[-1].set_xlabel("t (s)")
    torque = "torque free" if args.damping == 0 else rf"damping $M=-k\omega$, $k={args.damping:g}$"
    fig.suptitle(f"Body-frame angular velocity, J = {np.array2string(J, precision=4)} kg m², {torque}",
                 fontsize=10)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
