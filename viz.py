"""Animate the CubeSat model rotating under the torque-free (or damped) Euler equations.

GIF: left, the STL model in a fixed (inertial) frame, with the angular momentum L (fixed in space,
gray) and the angular velocity w (black); right, w1, w2, w3 (principal frame) vs time, with a
cursor at the current frame. With --snapshots, a still filmstrip of the model at those times instead.

The dynamics use the Onshape inertia matrices in sim.py; the mesh is only drawn. We integrate
Euler's equations together with the attitude R(t) (body -> inertial):
    I w' = M - w x I w,     R' = R [w]x,     M = -K w (K = 0 by default).
The inertial frame is chosen so that L points straight up at t = 0.

Usage
    python viz.py --out anim.gif                                    # WITHARM, near the intermediate axis
    python viz.py --model noarm --axis 1 --eps 0.3 --out anim.gif   # symmetric body, precession
    python viz.py --gains 0.05 0.01 0.03 --omega 5 --eps 0.3 --tend 10 --out anim.gif   # damped
    python viz.py --snapshots 0 15 22 26 30 40 --out snapshots.pdf
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import solve_ivp

import sim
from sim import INK

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "noarm": ("models/NOARM.stl", "pbj"),
    "witharm": ("models/WITHARM.stl", "pbj-arm"),
}
# Body axes of each preset, as STL axis indices: sim.PBJ_ARM relabels the STL axes (x, y, z) -> (z, x, y).
AXES = {"noarm": [0, 1, 2], "witharm": [2, 0, 1]}
# Labels w1, w2, w3 used in the plots, as sorted principal-axis indices. The paper's symmetric case has
# J1 = J2 with symmetry axis e3, so for NOARM the sorted symmetry axis (index 0) is shown as w3
# (a cyclic relabeling, so the frame stays right-handed). --axis still counts the sorted axes.
PLOT_ORDER = {"noarm": [1, 2, 0], "witharm": [0, 1, 2]}
AXIS_NAMES = ["minor", "intermediate", "major"]
LGRAY = "#9c9c9c"
GAIN_SCALES = [1.0, 0.5, 0.25]  # damped snapshots: plot |w(t)| for these multiples of K
FRAMES, FPS, DPI = 300, 20, 80

# Part colors matching the Onshape render. STL has no color, so parts are found by position
# (STL frame, meters): body footprint |x|,|y| <= 0.05, z in [0, 0.2]; panels at z ~ [-0.003, 0];
# arm rod along +x from the body face to x = 0.09, sensor (hand) beyond that.
PART_COLORS = {
    "rails": "#d4d4d4",  # aluminum frame
    "recess": "#9a9a9a",  # pocket walls around the cells
    "cells": "#10104a",  # navy solar cells
    "endplate": "#4a6e35",  # green end plate (+z end)
    "endplate_low": "#6e6e6e",  # -z end plate (not visible in the Onshape render; color assumed)
    "panels": "#151515",  # black deployed panels
    "rod": "#8c8c8c",
    "hand": "#f2a900",
}


def load_stl(path):
    """Triangles (N, 3, 3) from a binary STL."""
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.fromfile(path, dtype=dt, offset=84)["v"].astype(float)


def unit_normals(V):
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-15)


def part_colors(V):
    """RGB per triangle for the PBJ models (V in the STL frame, before shifting to the CoM)."""
    c = V.mean(axis=1)
    n = unit_normals(V)
    inside = np.max(np.abs(c[:, :2]), axis=1) <= 0.0505
    part = np.full(len(V), "rails", dtype=object)
    side = (np.abs(n[:, 0]) > 0.99) | (np.abs(n[:, 1]) > 0.99)
    coord = np.where(np.abs(n[:, 0]) > 0.99, c[:, 0], c[:, 1])
    part[side & np.isclose(np.abs(coord), 0.0415, atol=1e-4)] = "recess"
    part[(np.abs(n[:, 2]) > 0.99) & inside & (c[:, 2] > 0.001) & (c[:, 2] < 0.199)] = "recess"
    part[side & np.isclose(np.abs(coord), 0.048, atol=1e-4)] = "cells"
    part[inside & (c[:, 2] > 0.2001)] = "endplate"
    part[inside & (c[:, 2] < -0.0001)] = "endplate_low"
    part[~inside & (c[:, 2] < 0.002)] = "panels"
    part[~inside & (c[:, 2] >= 0.002) & (c[:, 0] < 0.09)] = "rod"
    part[~inside & (c[:, 2] >= 0.002) & (c[:, 0] >= 0.09)] = "hand"
    return np.array([to_rgb(PART_COLORS[p]) for p in part])


def volume_centroid(V):
    """Center of mass of the closed mesh, assuming uniform density."""
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    return (vol[:, None] * (a + b + c) / 4).sum(0) / vol.sum()


def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rotation_to_z(v):
    """Rotation matrix taking direction v to +z."""
    v = v / np.linalg.norm(v)
    c = v[2]
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    K = hat(np.cross(v, [0.0, 0.0, 1.0]))
    return np.eye(3) + K + K @ K / (1 + c)


def simulate_attitude(I, w0, R0, t_end, K, n):
    """K: 3x3 damping gain in the body (STL) frame, M = -K w. Returns t, w[n, 3], R[n, 3, 3]."""
    Iinv = np.linalg.inv(I)

    def f(t, y):
        w, R = y[:3], y[3:].reshape(3, 3)
        dw = Iinv @ (-K @ w - np.cross(w, I @ w))
        return np.concatenate([dw, (R @ hat(w)).ravel()])

    sol = solve_ivp(f, (0, t_end), np.concatenate([w0, R0.ravel()]), method="DOP853",
                    t_eval=np.linspace(0, t_end, n), rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    w = sol.y[:3].T
    U, _, Vt = np.linalg.svd(sol.y[3:].T.reshape(-1, 3, 3))  # re-orthonormalize R (drift is tiny)
    return sol.t, w, U @ Vt


def save_snapshots(out, times, t, wp, model_artists, setup3d, curves=None):
    """Filmstrip: the model at each requested time (top) above w(t) with those times marked.

    curves: optional list of (label, |w(t)|, Gronwall bound), plotted instead of the components
    (on a plot 3x as tall)."""
    idx = [int(np.argmin(np.abs(t - ts))) for ts in times]
    k = len(idx)
    strip, plot_h, below, gap = 2.46, 1.32 * (3 if curves else 1), 0.44, 0.09  # inches
    H = strip + gap + plot_h + below
    fig = plt.figure(figsize=(2.2 * k, H))
    for m, n in enumerate(idx):
        ax = fig.add_axes((m / k, 1 - (strip + gap) / H, 1 / k, strip / H), projection="3d")
        setup3d(ax)
        model_artists(ax, n)
        ax.text2D(0.5, 0.02, f"t = {t[n]:.0f} s", transform=ax.transAxes, ha="center", fontsize=10)
    ax2 = fig.add_axes((0.07, below / H, 0.9, plot_h / H))
    if curves:  # damped: |w| for several gains, bounds dashed
        for c, (label, norm, bound) in zip(sim.COLORS, curves):
            ax2.plot(t, norm, color=c, lw=1.8, label=label)
            ax2.plot(t, bound, color=c, lw=1.0, ls="--")
        ax2.plot([], [], color=INK, lw=1.0, ls="--", label="Gronwall bound")
    else:
        for j in range(3):
            ax2.plot(t, wp[:, j], color=sim.COLORS[j], lw=1.8, label=rf"$\omega_{j + 1}$")
    for n in idx:
        ax2.axvline(t[n], color=INK, lw=0.8, ls=":")
    ax2.axhline(0, color=LGRAY, lw=0.8)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel(r"$\|\omega\|$ (rad/s)" if curves else "rad/s")
    sim.style(ax2)
    ax2.set_xlim(t[0], t[-1])
    ax2.legend(loc="best", ncol=4 if curves else 3, frameon=False, fontsize=9)
    fig.savefig(out, dpi=200)
    print(f"saved {out} (gray arrow L, black arrow w)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, default="witharm")
    p.add_argument("--axis", type=int, choices=(1, 2, 3), default=2,
                   help="principal axis to spin near (sorted J1<=J2<=J3)")
    p.add_argument("--omega", type=float, default=1.0, help="spin rate, rad/s")
    p.add_argument("--eps", type=float, default=0.01, help="perturbation on the other principal axes, rad/s")
    p.add_argument("--tend", type=float, default=60.0, help="simulated seconds")
    p.add_argument("--gains", type=float, nargs=3, metavar=("K1", "K2", "K3"),
                   help="diagonal damping gain K in the principal frame (paper labels), M = -K w")
    p.add_argument("--title", default="", help="GIF title")
    p.add_argument("--snapshots", type=float, nargs="+", metavar="T",
                   help="instead of a GIF, save a still filmstrip of the model at these times, s")
    p.add_argument("--out", required=True, help="output path (GIF, or PNG/PDF with --snapshots)")
    args = p.parse_args()

    stl, preset = MODELS[args.model]
    V = load_stl(os.path.join(HERE, stl))
    com = volume_centroid(V)
    colors = part_colors(V)
    V = (V - com)[..., AXES[args.model]]  # into the preset's body axes
    I = sim.PRESETS[preset]
    J, P = sim.principal_frame(I)  # columns of P: principal axes in the body frame
    print(f"{args.model}: J = {J}, center of mass used = {com.round(5)} m, "
          f"spin near {AXIS_NAMES[args.axis - 1]} axis")
    order = PLOT_ORDER[args.model]

    def principal_gains(gains):
        """Paper-label gains -> sorted principal frame."""
        Ks = np.empty(3)
        Ks[order] = gains
        return Ks

    wp0 = np.full(3, args.eps)
    wp0[args.axis - 1] = args.omega
    w0 = P @ wp0  # body frame
    R0 = rotation_to_z(I @ w0)  # inertial frame with L along +z
    K = P @ np.diag(principal_gains(args.gains)) @ P.T if args.gains else np.zeros((3, 3))
    t, w, R = simulate_attitude(I, w0, R0, args.tend, K, FRAMES)
    wp = (w @ P)[:, order]  # principal-frame components, paper labels
    Lin = np.einsum("nij,jk,nk->ni", R, I, w)  # L in inertial frame (constant if K = 0)

    # geometry for drawing
    nrm = unit_normals(V)
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    span = 0.75 * np.max(np.linalg.norm(V.reshape(-1, 3), axis=1))
    wscale = 1.35 * span / np.max(np.linalg.norm(w, axis=1))
    Lscale = 1.35 * span / np.linalg.norm(Lin[0])

    def model_artists(ax, n):
        """Draw the model, L and w at frame n into a 3D axis; return the artists."""
        Rn = R[n]
        shade = 0.45 + 0.55 * np.clip(nrm @ Rn.T @ light, 0, 1)
        poly = Poly3DCollection(V @ Rn.T, facecolors=np.clip(shade[:, None] * colors + 0.04, 0, 1),
                                edgecolors="none")
        ax.add_collection3d(poly)
        return [
            poly,
            ax.quiver(0, 0, 0, *(Lin[n] * Lscale), color=LGRAY, lw=2.5, arrow_length_ratio=0.12),
            ax.quiver(0, 0, 0, *(Rn @ w[n] * wscale), color=INK, lw=2, arrow_length_ratio=0.12),
        ]

    def setup3d(ax):
        lim = span * 1.2
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.view_init(elev=18, azim=-60)

    if args.snapshots:
        curves = None
        if args.gains:  # |w(t)| for multiples of K (model shown uses 1 K); bound sqrt(2E0/Jmin) e^(-Kmin t/Jmax)
            E0 = 0.5 * wp0 @ (J * wp0)
            curves = []
            for sc in GAIN_SCALES:
                Kp = sc * np.asarray(args.gains)
                _, ws = sim.simulate(J, wp0, args.tend, k=principal_gains(Kp), n=len(t))
                norm = np.linalg.norm(ws, axis=0)
                bound = np.sqrt(2 * E0 / J.min()) * np.exp(-Kp.min() / J.max() * t)
                print(f"{sc:g}K: Gronwall bound holds: {bool(np.all(norm <= bound * (1 + 1e-9)))}")
                curves.append((r"$K$" if sc == 1 else rf"${sc:g}K$", norm, bound))
        save_snapshots(args.out, args.snapshots, t, wp, model_artists, setup3d, curves)
        return

    fig = plt.figure(figsize=(10, 4.6))
    ax3 = fig.add_axes((0.0, 0.0, 0.48, 0.95), projection="3d")
    ax2 = fig.add_axes((0.55, 0.14, 0.42, 0.72))
    for j in range(3):
        ax2.plot(t, wp[:, j], color=sim.COLORS[j], lw=2, label=rf"$\omega_{j + 1}$")
    ax2.axhline(0, color=LGRAY, lw=0.8)
    cursor = ax2.axvline(0, color=INK, lw=1)
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("rad/s")
    sim.style(ax2)
    ax2.legend(loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(args.title, fontsize=11)
    setup3d(ax3)

    arts = []
    writer = PillowWriter(fps=FPS)
    with writer.saving(fig, args.out, dpi=DPI):
        for n in range(len(t)):
            for a in arts:
                a.remove()
            arts = model_artists(ax3, n) + [
                ax3.text2D(0.02, 0.95, f"t = {t[n]:5.1f} s", transform=ax3.transAxes, fontsize=10),
                ax3.text2D(0.02, 0.89, "gray: L (fixed)   black: ω", transform=ax3.transAxes,
                           fontsize=9, color=INK),
            ]
            cursor.set_xdata([t[n], t[n]])
            writer.grab_frame()
    print(f"saved {args.out} ({len(t)} frames, {args.tend / len(t) * FPS:.2f}x real time at {FPS} fps)")


if __name__ == "__main__":
    main()
