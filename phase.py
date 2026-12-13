"""Momentum and energy ellipsoids for the torque-free Euler equations (uses sim.py for the model).

ellipsoids.png: fixed momentum ellipsoid |J w|^2 = L^2 and a growing energy ellipsoid (1/2) w.Jw = E,
in the principal frame (J1 < J2 < J3). Their intersection (the solution paths) goes from loops around
e3, to the separatrix through e2, to loops around e1.

Usage
    python phase.py --out figures/ellipsoids.png        # PBJ with the arm deployed
    python phase.py --inertia "1 0 0 0 2 0 0 0 3"
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import sim

BLUE, ORANGE = sim.COLORS[0], sim.COLORS[1]
INK = "#222222"


ALPHA_SURF = 0.4


def ellipsoid_quads(semi, nu=90, nv=45):
    """Quads (N, 4, 3) and outward unit normals (N, 3) of the ellipsoid with these semi-axes."""
    u = np.linspace(0, 2 * np.pi, nu + 1)
    v = np.linspace(0, np.pi, nv + 1)
    U, V = np.meshgrid(u, v)
    P = np.stack([semi[0] * np.cos(U) * np.sin(V), semi[1] * np.sin(U) * np.sin(V), semi[2] * np.cos(V)], -1)
    Q = np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]], axis=2).reshape(-1, 4, 3)
    c = Q.mean(axis=1)
    n = c / np.asarray(semi) ** 2                                # gradient of sum (x_i / s_i)^2
    return Q, n / np.linalg.norm(n, axis=1, keepdims=True)


def intersection_curves(J, L, E2):
    """Curves where |J w|^2 = L^2 meets w.Jw = E2, as a list of 3 x N arrays."""
    if np.isclose(E2, L**2 / J[1]):                          # separatrix: two ellipses through +-e2
        k = np.sqrt(J[0] * (J[1] - J[0]) / (J[2] * (J[2] - J[1])))
        th = np.linspace(0, 2 * np.pi, 600)
        curves = []
        for s in (1, -1):
            u = np.array([1.0, 0.0, s * k])
            u /= np.linalg.norm(u)
            A = L / np.linalg.norm(J * u)
            curves.append(np.outer(u, A * np.cos(th)) + np.outer([0, 1.0, 0], L / J[1] * np.sin(th)))
        return curves
    # otherwise each curve crosses the plane w2 = 0: solve the two equations for w1^2, w3^2
    x2, z2 = np.linalg.solve([[J[0] ** 2, J[2] ** 2], [J[0], J[2]]], [L**2, E2])
    x, z = np.sqrt(max(x2, 0.0)), np.sqrt(max(z2, 0.0))
    starts = [(x, 0.0, z), (x, 0.0, -z)] if E2 < L**2 / J[1] else [(x, 0.0, z), (-x, 0.0, z)]
    curves = []
    for w0 in starts:
        _, w = sim.simulate(J, np.array(w0), 200.0, n=8000)  # several periods; the path closes on itself
        curves.append(w)
    return curves


def ellipsoids(J, Omega, out, elev=32, azim=52):
    """Fixed momentum ellipsoid |Jw|^2 = L^2, growing energy ellipsoid w.Jw = 2T, and their intersection."""
    L = J[1] * Omega
    lo, mid, hi = L**2 / J[2], L**2 / J[1], L**2 / J[0]       # 2T at spin about e3, e2, e1
    cases = [(lo + 0.12 * (mid - lo), "low energy (stable)"),
             (mid, "saddle"),
             (mid + 0.85 * (hi - mid), "high energy (stable)")]
    e, a = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    light = np.array([0.3, -0.4, 0.85])
    light /= np.linalg.norm(light)
    blue, orange = np.array(to_rgb(BLUE)), np.array(to_rgb(ORANGE))
    R = 1.35 * L / J[0]

    fig = plt.figure(figsize=(13, 4.6))
    for p, (E2, title) in enumerate(cases):
        ax = fig.add_axes((p / 3, 0.06, 1 / 3, 0.86), projection="3d")
        Qm, nm = ellipsoid_quads(L / J)
        Qe, ne = ellipsoid_quads(np.sqrt(E2 / J))
        shade = lambda n: 0.55 + 0.45 * np.clip(n @ light, 0, 1)
        # both surfaces translucent, near halves only (far halves would just muddy the colors), in one
        # collection so their faces are depth-sorted together
        fm, fe = nm @ view > 0, ne @ view > 0
        cm = np.column_stack([shade(nm[fm])[:, None] * blue, np.full(fm.sum(), ALPHA_SURF)])
        ce = np.column_stack([shade(ne[fe])[:, None] * orange, np.full(fe.sum(), ALPHA_SURF)])
        ax.add_collection3d(Poly3DCollection(np.concatenate([Qe[fe], Qm[fm]]),
                                             facecolors=np.concatenate([ce, cm]), edgecolors="none"))
        for w in intersection_curves(J, L, E2):
            g = (w / (L / J)[:, None] ** 2).T                   # momentum-ellipsoid normal
            g = (g @ view) / np.linalg.norm(g, axis=1)
            ax.plot(*np.where(g <= 0, w, np.nan), color=INK, lw=0.9, alpha=0.45, zorder=10)  # far side
            ax.plot(*np.where(g > 0, w, np.nan), color=INK, lw=2.4, zorder=11)               # near side
        if p == 1:
            for s in (1, -1):
                ax.plot(0, s * L / J[1], 0, "o", color=INK, ms=6 if s * view[1] > 0 else 4,
                        alpha=1 if s * view[1] > 0 else 0.45, zorder=12)
        for i in range(3):                                   # short axis stubs outside the surfaces
            d = np.eye(3)[i]
            r0 = max(L / J[i], np.sqrt(E2 / J[i]))
            ax.plot(*np.outer(d, [r0, 1.25 * r0]), color=INK, lw=1, zorder=9)
            ax.text(*(1.33 * r0 * d), f"$e_{i + 1}$", fontsize=11, ha="center", va="center")
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_zlim(-R, R)
        ax.set_box_aspect((1, 1, 1), zoom=1.6)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, y=0.93)
    fig.legend(handles=[Patch(color=ORANGE, alpha=ALPHA_SURF, label=r"$E$ ellipsoid"),
                        Patch(color=BLUE, alpha=ALPHA_SURF, label=r"$L$ ellipsoid"),
                        plt.Line2D([], [], color=INK, lw=2.4, label="intersection (solution path)")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(out, dpi=200)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sim.PRESETS, default="pbj-arm")
    p.add_argument("--inertia", help="9 numbers, row-major (overrides --preset)")
    p.add_argument("--omega", type=float, default=1.0, help="spin rate Omega, rad/s")
    p.add_argument("--out", default="ellipsoids.png")
    args = p.parse_args()

    I = np.array(args.inertia.split(), dtype=float).reshape(3, 3) if args.inertia else sim.PRESETS[args.preset]
    J, _ = sim.principal_frame(I)
    if not (J[0] < J[1] < J[2]):
        raise SystemExit(f"need three distinct moments for this plot, got {J}")
    print("principal moments J1 < J2 < J3 (kg m^2):", J)
    ellipsoids(J, args.omega, args.out)


if __name__ == "__main__":
    main()
