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
    python sim.py --symmetric-combined --tend 60    # axisymmetric PBJ: closed form vs numerical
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


def simulate(J, w0, t_end, k: "float | np.ndarray" = 0.0, n=4000):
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


def symmetric_check(J, spin, amp, t_end, out=None, ax=None):
    """Axisymmetric body: compare the numerical solution with the closed form.

    The symmetry axis s is the principal axis whose moment differs from the other two
    (the equal pair is the transverse plane). With w_s(0) = spin and transverse amplitude amp,
        w_s = spin,  w_a = amp cos(Omega t),  w_b = amp sin(Omega t),
        Omega = spin (J_s - J_t) / J_t      (body precession rate).
    The plot labels the axes as in the paper: the pair (a, b) as w1, w2 and the symmetry axis as w3
    (a cyclic relabeling, so the frame stays right-handed).
    """
    gaps = [abs(J[1] - J[2]), abs(J[0] - J[2]), abs(J[0] - J[1])]  # gap of the pair excluding i
    s = int(np.argmin(gaps))
    a, b = (s + 1) % 3, (s + 2) % 3  # cyclic after s, so w_a' = -Omega w_b, w_b' = Omega w_a
    Jt = 0.5 * (J[a] + J[b])
    Om = spin * (J[s] - Jt) / Jt
    print(f"symmetry axis e{s + 1}: J_s = {J[s]:.6g}, J_t = {Jt:.6g} (pair differs by {gaps[s]:.2g})")
    print(f"body precession rate Omega = {Om:.4f} rad/s, period {2 * np.pi / abs(Om):.2f} s")

    w0 = np.zeros(3)
    w0[s], w0[a] = spin, amp
    t, w = simulate(J, w0, t_end)
    exact = np.zeros_like(w)
    exact[s] = spin
    exact[a] = amp * np.cos(Om * t)
    exact[b] = amp * np.sin(Om * t)
    print(f"max |numerical - closed form| = {np.max(np.abs(w - exact)):.2e} rad/s")

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for n, j in enumerate((a, b, s)):  # paper labels: w1, w2 transverse, w3 symmetry axis
        ax.plot(t, w[j], color=COLORS[n], lw=2, label=rf"$\omega_{n + 1}$")
    for j in (a, b, s):
        ax.plot(t, exact[j], color="#222222", lw=1, ls="--",
                label="closed form" if j == s else None)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("rad/s")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.92), frameon=False, fontsize=9)
    if fig is not None and out:
        fig.savefig(out, dpi=200)
        print("saved", out)


def sym_circles(ax1, J, C=1.0, amps=(0.2, 0.4, 0.6, 0.8), highlight=None):
    """Axisymmetric body: (w1, w2) phase portrait at w3 = C (paper labels). Circles of radius A at the
    precession rate Omega; `highlight` draws the circle of that radius in black (e.g. the one plotted
    against time next to it)."""
    gaps = [abs(J[1] - J[2]), abs(J[0] - J[2]), abs(J[0] - J[1])]
    s = int(np.argmin(gaps))
    a, b = (s + 1) % 3, (s + 2) % 3
    Jt = 0.5 * (J[a] + J[b])
    Om = C * (J[s] - Jt) / Jt
    blue, ink, gray = COLORS[0], "#222222", "#b0b0b0"
    lim = 1.15 * abs(C)
    # left: (w1, w2) at w3 = C
    g = np.linspace(-lim, lim, 41)
    X, Y = np.meshgrid(g, g)
    ax1.streamplot(X, Y, -Om * Y, Om * X, color=gray, linewidth=0.7, density=1.0, arrowsize=0.8)
    T = 2 * np.pi / abs(Om)
    for A in sorted(set(np.array(amps) * abs(C)) | ({highlight} if highlight else set())):
        col = ink if highlight is not None and np.isclose(A, highlight) else blue
        w0 = np.zeros(3)
        w0[s], w0[a] = C, A
        t, w = simulate(J, w0, T, n=1500)
        x, y = w[a], w[b]
        ax1.plot(x, y, color=col, lw=2.4 if col == ink else 2)
        m = len(t) // 8                                  # arrow showing the direction of travel
        ax1.annotate("", xy=(x[m + 15], y[m + 15]), xytext=(x[m], y[m]),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=16))
        ax1.plot(A, 0, "o", color=ink, ms=3.5)
    ax1.plot(0, 0, "o", color=ink, ms=5)
    ax1.text(0.02, 0.02, rf"$\omega_3 = C = {C:g}$ rad/s,  $\Omega = {Om:.3f}$ rad/s", transform=ax1.transAxes, fontsize=9, color=ink,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax1.set_xlabel(r"$\omega_1$ (rad/s)")
    ax1.set_ylabel(r"$\omega_2$ (rad/s)")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_aspect("equal")
    ax1.grid(True, color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)


def symmetric_combined(J, spin, amp, t_end, out):
    """Axisymmetric body: closed-form check (w vs t, left) next to the (w1, w2) phase portrait (right);
    the circle traced by the left-hand solution is drawn in black on the right."""
    fig = plt.figure(figsize=(13, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1])
    symmetric_check(J, spin, amp, t_end, ax=fig.add_subplot(gs[0]))
    sym_circles(fig.add_subplot(gs[1]), J, C=spin, amps=(0.6, 0.9), highlight=amp)
    fig.savefig(out, dpi=200)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="pbj")
    p.add_argument("--inertia", help="9 numbers, row-major (overrides --preset)")
    p.add_argument("--omega", type=float, default=1.0, help="nominal spin rate Omega, rad/s")
    p.add_argument("--eps", type=float, default=1e-3, help="perturbation on the other two axes, rad/s")
    p.add_argument("--tend", type=float, default=120.0, help="simulation length, s")
    p.add_argument("--damping", type=float, default=0.0, help="gain k in M = -k w (N m s)")
    p.add_argument("--out", default="omega_vs_t.png")
    p.add_argument("--symmetric-combined", action="store_true",
                   help="axisymmetric body: closed-form check next to the (w1, w2) phase portrait")
    p.add_argument("--amp", type=float, default=0.3, help="transverse amplitude A for --symmetric-combined, rad/s")
    args = p.parse_args()

    I = np.array(args.inertia.split(), dtype=float).reshape(3, 3) if args.inertia else PRESETS[args.preset]
    J, R = principal_frame(I)
    print("principal moments J1 <= J2 <= J3 (kg m^2):", J)
    print("principal axes (columns, in the original body frame):\n", R)

    if args.symmetric_combined:
        symmetric_combined(J, args.omega, args.amp, args.tend, args.out)
        return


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
