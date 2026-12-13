"""Phase plots for the torque-free Euler equations (uses sim.py for the model).

Makes three figures (principal frame, J1 < J2 < J3):
  phase_planes.png     transverse phase plane at each equilibrium Omega*e_i:
                       linearized flow (gray streamlines) + nonlinear trajectories (blue),
                       saddle eigen-directions (orange) at the intermediate axis.
  ellipsoids.png       fixed momentum ellipsoid |J w|^2 = L^2 and a growing energy ellipsoid
                       w.Jw = 2T; their intersection (the solution paths) goes from loops around
                       e3, to the separatrix through e2, to loops around e1.
  momentum_sphere.png  orbits of L = J w on the sphere |L| = const; separatrix in orange.

Usage
    python phase.py                       # PBJ with the arm deployed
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
GRAY, INK = "#b0b0b0", "#222222"


def style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def coefficients(J):
    """a, b, c with  w1' = a w2 w3,  w2' = b w1 w3,  w3' = c w1 w2."""
    J1, J2, J3 = J
    return np.array([(J2 - J3) / J1, (J3 - J1) / J2, (J1 - J2) / J3])


def phase_planes(J, Omega, out, half=0.05, n_traj=8):
    coef = coefficients(J)
    names = ["minor axis $e_1$ (center)", "intermediate axis $e_2$ (saddle)", "major axis $e_3$ (center)"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)

    for i, ax in enumerate(axes):
        j, k = [m for m in range(3) if m != i]
        pj, pk = coef[j] * Omega, coef[k] * Omega          # linearization: wj' = pj wk, wk' = pk wj
        g = np.linspace(-half, half, 41)
        X, Y = np.meshgrid(g, g)
        ax.streamplot(X, Y, pj * Y, pk * X, color=GRAY, linewidth=0.7, density=1.1, arrowsize=0.8)

        # nonlinear trajectories, projected to (wj, wk)
        lam2 = pj * pk
        if lam2 < 0:  # center: nested orbits from starts along the wj axis
            T = 2 * np.pi / np.sqrt(-lam2)
            starts = [(r, 0.0) for r in np.linspace(0.2, 0.9, n_traj // 2) * half]
        else:         # saddle: start just off the stable direction, so paths come in then leave
            T = 40.0
            s_dir = np.array([1.0, -np.sign(pj) * np.sqrt(pk / pj)])
            s_dir /= np.linalg.norm(s_dir)
            perp = np.array([-s_dir[1], s_dir[0]])
            starts = [sg * (0.95 * half * s_dir / np.max(np.abs(s_dir))) + off * half * perp
                      for sg in (1, -1) for off in (-0.25, -0.08, 0.08, 0.25)]
        for wj0, wk0 in starts:
            w0 = np.zeros(3)
            w0[i], w0[j], w0[k] = Omega, wj0, wk0
            t, w = sim.simulate(J, w0, T, n=3000)
            inside = (np.abs(w[j]) <= 1.05 * half) & (np.abs(w[k]) <= 1.05 * half)
            stop = np.argmin(inside) if not inside.all() else len(t)
            ax.plot(w[j][:stop], w[k][:stop], color=BLUE, lw=1.6)
            ax.plot(wj0, wk0, "o", color=BLUE, ms=4)

        if lam2 > 0:  # saddle: eigen-directions of [[0, pj], [pk, 0]] are (1, +-sqrt(pk/pj))
            s = np.sqrt(pk / pj)
            for sign in (1, -1):
                v = np.array([1.0, sign * s]) / np.hypot(1, s)
                ls = "-" if np.sign(pj) * sign > 0 else "--"
                ax.plot([-2 * half * v[0], 2 * half * v[0]], [-2 * half * v[1], 2 * half * v[1]],
                        color=ORANGE, lw=2, ls=ls)
            ax.text(0.02, 0.02, f"eigenvalues $\\pm${np.sqrt(lam2):.3f} 1/s\nsolid: unstable, dashed: stable",
                    transform=ax.transAxes, fontsize=8, color=INK, va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
        else:
            ax.text(0.02, 0.02, f"eigenvalues $\\pm${np.sqrt(-lam2):.3f}$i$ 1/s",
                    transform=ax.transAxes, fontsize=8, color=INK, va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

        ax.plot(0, 0, "o", color=INK, ms=5)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.set_xlabel(rf"$\omega_{j + 1}$ (rad/s)")
        ax.set_ylabel(rf"$\omega_{k + 1}$ (rad/s)")
        ax.set_title(f"Near {Omega:g}·{names[i]}", fontsize=10, loc="left")
        style(ax)

    fig.suptitle(f"Transverse phase planes, J = {np.array2string(J, precision=4)} kg m²  "
                 "(gray: linearized flow, blue: nonlinear solutions)", fontsize=10)
    fig.savefig(out, dpi=200)
    print("saved", out)


def ellipsoid_surface(semi, n=60):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n // 2))
    return (semi[0] * np.cos(u) * np.sin(v), semi[1] * np.sin(u) * np.sin(v), semi[2] * np.cos(v))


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
    cases = [(lo + 0.12 * (mid - lo), "low energy: loops around $\\pm e_3$ (stable)"),
             (mid, "$2T = L^2/J_2$: separatrix through $\\pm e_2$ (saddle)"),
             (mid + 0.85 * (hi - mid), "high energy: loops around $\\pm e_1$ (stable)")]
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
        ax.set_title(f"{'abc'[p]}) {title}", fontsize=10, y=0.93)
    fig.legend(handles=[Patch(color=BLUE, alpha=ALPHA_SURF, label=r"momentum ellipsoid $|J\omega|^2 = L^2$ (fixed)"),
                        Patch(color=ORANGE, alpha=ALPHA_SURF, label=r"energy ellipsoid $\omega\cdot J\omega = 2T$ (growing)"),
                        plt.Line2D([], [], color=INK, lw=2.4, label="intersection = solution paths")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(out, dpi=200)
    print("saved", out)


def front(P, elev, azim):
    """Copy of 3xN points with those on the far side of the sphere set to NaN."""
    e, a = np.radians(elev), np.radians(azim)
    v = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    P = np.array(P, dtype=float)
    P[:, np.tensordot(v, P, axes=1) < 0] = np.nan
    return P


def momentum_sphere(J, Omega, out, n_orbits=7, elev=20, azim=40):
    Lmag = Omega * J[1]                     # scale so |w| ~ Omega
    fig = plt.figure(figsize=(6.5, 6.2), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    sph = np.array(ellipsoid_surface(np.ones(3), n=60))
    ax.plot_wireframe(*front(sph.reshape(3, -1), elev, azim).reshape(sph.shape),
                      color=GRAY, alpha=0.5, lw=0.4, rstride=3, cstride=3)

    # every orbit crosses the L2 = 0 great circle: start there, at angles avoiding the separatrix
    th_sep = np.arctan(np.sqrt((1 / J[0] - 1 / J[1]) / (1 / J[1] - 1 / J[2])))  # separatrix at L3/L1 = tan(th_sep)
    ths = np.concatenate([np.linspace(0.08, th_sep - 0.06, n_orbits // 2 + 1),
                          np.linspace(th_sep + 0.06, np.pi / 2 - 0.02, n_orbits // 2 + 1)])
    for th in ths:
        for sx, sz in ((1, 1), (-1, -1)):
            L0 = Lmag * np.array([sx * np.cos(th), 0.0, sz * np.sin(th)])
            t, w = sim.simulate(J, L0 / J, 300.0, n=8000)
            L = (J[:, None] * w) / Lmag
            ax.plot(*front(L, elev, azim), color=BLUE, lw=1.3)

    # separatrix: two great circles in the planes L3 = +-tan(th_sep) L1
    s = np.linspace(0, 2 * np.pi, 400)
    for sign in (1, -1):
        n1 = np.array([np.cos(th_sep), 0, sign * np.sin(th_sep)])      # in-plane unit vector
        n2 = np.array([0, 1.0, 0])
        circ = np.outer(n1, np.cos(s)) + np.outer(n2, np.sin(s))
        ax.plot(*front(circ, elev, azim), color=ORANGE, lw=2.2)

    for i, lab in enumerate(["$e_1$ (stable)", "$e_2$ (unstable)", "$e_3$ (stable)"]):
        p = np.zeros(3)
        p[i] = 1.0
        ax.plot(*p[:, None], "o", color=INK, ms=5)
        q = 1.12 * p + np.array([0, 0, 0.08])
        ax.text(q[0], q[1], q[2], lab, fontsize=9, color=INK)

    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(plt.MaxNLocator(3))
    ax.set_xlabel(r"$L_1/|L|$")
    ax.set_ylabel(r"$L_2/|L|$")
    ax.set_zlabel(r"$L_3/|L|$")
    ax.plot([], [], color=BLUE, lw=1.5, label=r"orbits of $L = J\omega$")
    ax.plot([], [], color=ORANGE, lw=2.2, label="separatrix (through $\\pm e_2$)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_title(f"Momentum sphere, J = {np.array2string(J, precision=4)} kg m²", fontsize=10)
    fig.savefig(out, dpi=200)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sim.PRESETS, default="pbj-arm")
    p.add_argument("--inertia", help="9 numbers, row-major (overrides --preset)")
    p.add_argument("--omega", type=float, default=1.0, help="spin rate Omega, rad/s")
    p.add_argument("--prefix", default="", help="prefix for output file names")
    args = p.parse_args()

    I = np.array(args.inertia.split(), dtype=float).reshape(3, 3) if args.inertia else sim.PRESETS[args.preset]
    J, _ = sim.principal_frame(I)
    if not (J[0] < J[1] < J[2]):
        raise SystemExit(f"need three distinct moments for these plots, got {J}")
    print("principal moments J1 < J2 < J3 (kg m^2):", J)
    phase_planes(J, args.omega, f"{args.prefix}phase_planes.png")
    ellipsoids(J, args.omega, f"{args.prefix}ellipsoids.png")
    momentum_sphere(J, args.omega, f"{args.prefix}momentum_sphere.png")


if __name__ == "__main__":
    main()
