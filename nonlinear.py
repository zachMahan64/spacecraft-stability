"""Phase planes: full nonlinear torque-free Euler equations vs their linearization about Omega*e_i.

Linearization about Omega*e_i (transverse components j, k):
    [wj', wk'] = [[0, p_j Omega], [p_k Omega, 0]] [wj, wk],   w_i = Omega,
with p = (a, b, c) = ((J2-J3)/J1, (J3-J1)/J2, (J1-J2)/J3).

Figure (nonlinear_phase.png): for each axis, the transverse plane (wj, wk) over the whole range of
|w|, with the same starting points integrated by the nonlinear equations (solid, projected onto the
plane) and by the linearization (dashed).

Both conserve the same quadratic form in (wj, wk): the linearization conserves p_k wj^2 - p_j wk^2,
and eliminating w_i from |Jw|^2 and w.Jw gives J_j (J_j - J_i) wj^2 + J_k (J_k - J_i) wk^2 = const,
which is the same form up to a factor J_j J_k. So the two trace the same conics (ellipses near e1, e3,
hyperbolas near e2). The difference is how far along them they go: near e2 the linear solution runs
out to infinity, while the nonlinear one reaches w_i = 0 (the body is halfway through the flip),
turns back along the same arc, and returns to the start.

Usage
    python nonlinear.py --out figures/nonlinear_phase.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

import sim

INK, GRAY = "#222222", "#b0b0b0"


def style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def coefficients(J):
    J1, J2, J3 = J
    return np.array([(J2 - J3) / J1, (J3 - J1) / J2, (J1 - J2) / J3])


def linear_path(A, x0, t):
    return np.stack([expm(A * s) @ x0 for s in t], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sim.PRESETS, default="pbj-arm")
    p.add_argument("--omega", type=float, default=1.0, help="spin rate Omega, rad/s")
    p.add_argument("--out", default="nonlinear_phase.png")
    args = p.parse_args()

    J, _ = sim.principal_frame(sim.PRESETS[args.preset])
    if not (J[0] < J[1] < J[2]):
        raise SystemExit(f"need three distinct moments, got {J}")
    Om = args.omega
    coef = coefficients(J)
    lim = 1.3 * abs(Om)
    names = ["minor axis $e_1$ (center)", "intermediate axis $e_2$ (saddle)", "major axis $e_3$ (center)"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), constrained_layout=True)

    for i, ax in enumerate(axes):
        j, k = [m for m in range(3) if m != i]
        pj, pk = coef[j] * Om, coef[k] * Om
        A = np.array([[0.0, pj], [pk, 0.0]])
        lam2 = pj * pk

        if lam2 < 0:   # center: starts along the wj axis, small to large
            T = 2 * np.pi / np.sqrt(-lam2)
            starts = [np.array([r * abs(Om), 0.0]) for r in (0.1, 0.3, 0.5, 0.7)]
        else:          # saddle: starts on both transverse axes, far enough out that the hyperbolas bend
            T = 60.0
            starts = [np.array([sg * r * abs(Om), 0.0]) for r in (0.25, 0.5) for sg in (1, -1)] + \
                     [np.array([0.0, sg * r * abs(Om)]) for r in (0.1, 0.25) for sg in (1, -1)]
            for sign in (1, -1):  # eigen-directions of the linearization
                v = np.array([1.0, sign * np.sqrt(pk / pj)])
                v /= np.linalg.norm(v)
                ax.plot([-2 * lim * v[0], 2 * lim * v[0]], [-2 * lim * v[1], 2 * lim * v[1]],
                        color=GRAY, lw=1, ls="-" if np.sign(pj) * sign > 0 else "--", zorder=0)

        reach_n, reach_l = 0.0, 0.0
        for x0 in starts:
            w0 = np.zeros(3)
            w0[i], w0[j], w0[k] = Om, x0[0], x0[1]
            _, wn = sim.simulate(J, w0, T * (3 if lam2 < 0 else 1), n=6000)  # nonlinear period is longer
            t = np.linspace(0, T, 3000)
            wl = linear_path(A, x0, t)
            out = np.max(np.abs(wl), axis=0) > 1.05 * lim          # clip the linear path at the frame
            stop = np.argmax(out) if out.any() else len(t)
            ax.plot(wn[j], wn[k], color=sim.COLORS[0], lw=3, alpha=0.8)
            ax.plot(wl[0][:stop], wl[1][:stop], color=sim.COLORS[1], lw=1.4, ls=(0, (4, 3)))
            ax.plot(*x0, "o", color=INK, ms=3.5)
            flip = np.flatnonzero(np.diff(np.sign(wn[i])))
            if lam2 > 0:  # nonlinear turnarounds: w_i = 0, the farthest points from the axis
                ax.plot(wn[j][flip], wn[k][flip], "x", color=INK, ms=6, mew=1.5, ls="none")
            reach_n = max(reach_n, np.max(np.hypot(wn[j], wn[k])))
            reach_l = max(reach_l, np.max(np.hypot(wl[0], wl[1])))
        print(f"near {names[i]}: largest transverse |w| reached: nonlinear {reach_n:.3f}, "
              f"linear {reach_l:.3g} rad/s (over {T:.1f} s)")

        ax.plot(0, 0, "o", color=INK, ms=5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(rf"$\omega_{j + 1}$ (rad/s)")
        ax.set_ylabel(rf"$\omega_{k + 1}$ (rad/s)")
        ax.set_title(f"Near {Om:g}·{names[i]}", fontsize=10, loc="left")
        style(ax)

    axes[0].plot([], [], color=sim.COLORS[0], lw=3, alpha=0.8, label="nonlinear (projected)")
    axes[0].plot([], [], color=sim.COLORS[1], lw=1.4, ls=(0, (4, 3)), label="linearized")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    axes[1].plot([], [], "o", color=INK, ms=3.5, ls="none", label="start")
    axes[1].plot([], [], "x", color=INK, ms=6, mew=1.5, ls="none", label=r"nonlinear turns back ($\omega_2 = 0$)")
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
