"""Rigid-body model shared by the figure scripts, and the axisymmetric phase portrait.

Given an inertia matrix I (any body frame), we
  1. symmetrize I and diagonalize it (Real Spectral Theorem) -> J = diag(J1<=J2<=J3),
  2. integrate Euler's equations in the principal frame,
         J w' + w x (J w) = M,   with M = 0 (torque free) or M = -k w (damping).

Run as a script, it draws the (w1, w2) phase portrait of the axisymmetric PBJ at w3 = --omega and
checks it against the closed form
    w3 = C,  w1 = A cos(Omega t),  w2 = A sin(Omega t),  Omega = C (J3 - J1) / J1
(paper labels: the symmetry axis is w3, a cyclic relabeling of the sorted axes).

Usage
    python sim.py --preset pbj --out figures/symmetric_phase.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# PBJ inertia matrix as written in the paper (kg m^2).
PBJ = np.array([
    [2.493286e-2,    2.42998212e-9,  1.067e-5],
    [2.42998212e-9,  2.493286e-2,    1.067e-5],
    [1.067e-5,       1.067e-5,       1.145652e-2],
])
# PBJ with the sensor arm deployed, as written in the paper (kg m^2). The Onshape (STL) axes are
# relabeled (x, y, z) -> (z, x, y) (a cyclic, right-handed relabeling) so that the principal moments
# come out in order, J1 < J2 < J3, along the body x, y, z axes. See AXES in viz.py.
PBJ_ARM = np.array([
    [1.508445e-2,     -2.347e-4,       7.62702521e-6],
    [-2.347e-4,        1.805196e-2,    1.13053378e-6],
    [7.62702521e-6,    1.13053378e-6,  2.46775e-2],
])

PRESETS = {"pbj": PBJ, "pbj-arm": PBJ_ARM}

# Categorical slots 1-3 (blue, orange, aqua), fixed order: w1, w2, w3.
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, GRAY = "#222222", "#b0b0b0"


def style(ax):
    """Light grid, no top/right spines."""
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def principal_frame(I):
    """Return (J, R): principal moments J (ascending) and R whose columns are principal axes."""
    I = np.asarray(I, dtype=float)
    asym = np.max(np.abs(I - I.T))
    if asym > 0:
        print(f"note: inertia matrix not symmetric (max |I - I^T| = {asym:.3g}); using (I + I^T)/2")
    J, R = np.linalg.eigh(0.5 * (I + I.T))  # eigh sorts eigenvalues ascending
    if np.any(J <= 0):
        raise ValueError(f"inertia matrix must be positive definite, got eigenvalues {J}")
    return J, R


def simulate(J, w0, t_end, k: "float | np.ndarray" = 0.0, n=4000):
    """Integrate w' = J^{-1} (M - w x J w), M = -k w, in the principal frame; return (t, w[3, n])."""
    def f(t, w):
        return (-k * w - np.cross(w, J * w)) / J

    sol = solve_ivp(f, (0.0, t_end), w0, method="DOP853",
                    t_eval=np.linspace(0.0, t_end, n), rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y


def symmetric_phase(J, out, C=1.0, amps=(0.2, 0.4, 0.6, 0.8)):
    """Axisymmetric body: (w1, w2) phase portrait at w3 = C, checked against the closed form."""
    gaps = [abs(J[1] - J[2]), abs(J[0] - J[2]), abs(J[0] - J[1])]
    s = int(np.argmin(gaps))                    # symmetry axis: the moment unlike the other two
    a, b = (s + 1) % 3, (s + 2) % 3
    Jt = 0.5 * (J[a] + J[b])
    Om = C * (J[s] - Jt) / Jt
    print(f"symmetry axis: J3 = {J[s]:.6g}, J1 = J2 = {Jt:.6g}; Omega = {Om:.4f} rad/s, "
          f"period {2 * np.pi / abs(Om):.2f} s")

    def start(A):
        w0 = np.zeros(3)
        w0[s], w0[a] = C, A
        return w0

    amps = np.array(amps) * abs(C)
    err = 0.0
    for A in amps:
        t, w = simulate(J, start(A), 60.0)
        exact = np.zeros_like(w)
        exact[s], exact[a], exact[b] = C, A * np.cos(Om * t), A * np.sin(Om * t)
        err = max(err, np.max(np.abs(w - exact)))
    print(f"max |numerical - closed form| over 60 s = {err:.2e} rad/s")

    fig, ax = plt.subplots(figsize=(5.5, 5.2), constrained_layout=True)
    lim = 1.15 * abs(C)
    g = np.linspace(-lim, lim, 41)
    X, Y = np.meshgrid(g, g)
    ax.streamplot(X, Y, -Om * Y, Om * X, color=GRAY, linewidth=0.7, density=1.0, arrowsize=0.8)
    for A in amps:
        t, w = simulate(J, start(A), 2 * np.pi / abs(Om), n=1500)
        x, y = w[a], w[b]
        ax.plot(x, y, color=COLORS[0], lw=2)
        m = len(t) // 8                                  # arrow showing the direction of travel
        ax.annotate("", xy=(x[m + 15], y[m + 15]), xytext=(x[m], y[m]),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[0], lw=2, mutation_scale=16))
        ax.plot(A, 0, "o", color=INK, ms=3.5)
    ax.plot(0, 0, "o", color=INK, ms=5)
    ax.text(0.02, 0.02, rf"$\omega_3 = C = {C:g}$ rad/s,  $\Omega = {Om:.3f}$ rad/s",
            transform=ax.transAxes, fontsize=9, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.set_xlabel(r"$\omega_1$ (rad/s)")
    ax.set_ylabel(r"$\omega_2$ (rad/s)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    style(ax)
    fig.savefig(out, dpi=200)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="pbj")
    p.add_argument("--omega", type=float, default=1.0, help="spin rate C about the symmetry axis, rad/s")
    p.add_argument("--out", default="symmetric_phase.png")
    args = p.parse_args()

    J, R = principal_frame(PRESETS[args.preset])
    print("principal moments J1 <= J2 <= J3 (kg m^2):", J)
    print("principal axes (columns, in the original body frame):\n", R)
    symmetric_phase(J, args.out, C=args.omega)


if __name__ == "__main__":
    main()
