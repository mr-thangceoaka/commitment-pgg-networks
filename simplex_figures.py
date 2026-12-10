import os
import sys
from itertools import product
from math import factorial

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from scipy.optimize import fsolve

import figstyle as fs
from figstyle import plt
import overlap_audit
import wm_err as e

overlap_audit.install()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT1 = os.path.join(HERE, "figures")
OUT2 = os.path.join(HERE, "figures")
NAMES = e.NAMES
COL = {"ACD": fs.BLUE, "ACC": "#8e5fb5", "ADD": fs.ORANGE, "NDD": "#3b3a37", "NCD": fs.AQUA}
Z, BETA = 100, 1.0
FACE = ("ACD", "ADD", "NDD")
VERT = np.array([[0.5, np.sqrt(3) / 2], [0.0, 0.0], [1.0, 0.0]])


def save(fig, folder, name):
    path = os.path.join(folder, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fs.to_rgb(path)
    plt.close(fig)
    print("saved", name)


def transition_data(omega):
    p = e.params(delta=1.0, omega=omega, alpha=0.0, eta=0.05)
    pi = e.stationary(Z, BETA, p)
    rho = np.zeros((8, 8))
    for a, b in product(range(8), repeat=2):
        if a != b:
            rho[a, b] = np.exp(e.log_fixation(a, b, Z, BETA, p)) * Z
    return pi, rho


POS = {"ACD": (0.0, 1.0), "ACC": (-1.05, 0.32), "NCD": (1.05, 0.32), "ADD": (-0.66, -0.82), "NDD": (0.66, -0.82)}
LABEL_AT = {("ADD", "NCD"): 0.2, ("ACC", "NDD"): 0.27, ("ACC", "NCD"): 0.8, ("ADD", "ACD"): 0.78,
            ("ADD", "ACC"): 0.5, ("ADD", "NDD"): 0.5}


def transitions():
    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDE_W, 3.0))
    shown = [NAMES.index(s) for s in POS]
    for ax, omega, title in zip(axes, (1.0, 0.0), ("Reward", "Punishment")):
        pi, rho = transition_data(omega)
        rest = 1 - pi[shown].sum()
        rad = 0.25
        for a, b in product(shown, repeat=2):
            if a >= b and not (rho[a, b] > 1 or rho[b, a] > 1):
                continue
            if a == b:
                continue
            na, nb = NAMES[a], NAMES[b]
            if rho[b, a] > rho[a, b]:
                continue
            ratio = rho[a, b]
            neutral = abs(np.log(ratio)) < np.log(1.2)
            if ratio < 1 and not neutral:
                continue
            pa, pb = np.array(POS[na]), np.array(POS[nb])
            u = (pb - pa) / np.linalg.norm(pb - pa)
            s0, s1 = pa + u * (rad + 0.02), pb - u * (rad + 0.02)
            if neutral:
                ax.add_patch(FancyArrowPatch(s0, s1, arrowstyle="-", ls=(0, (3, 2)), lw=0.9, color=fs.MUTED))
                continue
            lw = 0.7 + 0.55 * np.log10(ratio)
            ax.add_patch(FancyArrowPatch(s0, s1, arrowstyle="-|>", mutation_scale=9, lw=lw, color=fs.INK2,
                                         shrinkA=0, shrinkB=0))
            f = LABEL_AT.get((na, nb), 0.5)
            m = s0 + f * (s1 - s0)
            ax.text(m[0], m[1], f"{ratio:.1f}$\\rho_N$", fontsize=6.8, ha="center", va="center", color=fs.INK,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), zorder=4)
        for s in POS:
            x, y = POS[s]
            ax.add_patch(Circle((x, y), rad, color=COL[s], zorder=5))
            ink = "white"
            ax.text(x, y + 0.06, s, ha="center", va="center", fontsize=7.5, color=ink, zorder=6, weight="bold")
            ax.text(x, y - 0.09, f"{100 * pi[NAMES.index(s)]:.0f}%", ha="center", va="center", fontsize=7,
                    color=ink, zorder=6)
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.3, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-1.4, 1.5, "A" if omega == 1.0 else "B", fontsize=11, weight="bold", va="top")
        ax.text(0.0, 1.5, title, fontsize=9, ha="center", va="top")
        ax.text(0.0, -1.27, f"other strategies together: {100 * rest:.1f}%", fontsize=6.8, ha="center",
                va="bottom", color=fs.INK2)
        print(title, {NAMES[k]: round(100 * pi[k], 2) for k in range(8)})
    fig.subplots_adjust(wspace=0.02)
    save(fig, OUT1, "fig_transitions.png")


def face_tables(p):
    G = p["G"]
    idx = [NAMES.index(s) for s in FACE]
    combos = [c for c in product(range(G), repeat=3) if sum(c) == G - 1]
    tab = np.zeros((len(combos), 3))
    for k, c in enumerate(combos):
        others = [idx[0]] * c[0] + [idx[1]] * c[1] + [idx[2]] * c[2]
        for j in range(3):
            tab[k, j] = e.group_payoff_err(idx[j], others, p)
    coef = np.array([factorial(G - 1) / np.prod([factorial(v) for v in c]) for c in combos])
    return np.array(combos), coef, tab


def make_rhs(p):
    combos, coef, tab = face_tables(p)

    def payoffs(x):
        x = np.clip(x, 0, 1)
        w = coef * np.prod(np.power(x[None, :], combos), axis=1)
        return w @ tab

    def rhs(x):
        P = payoffs(x)
        return x * (P - x @ P)

    return rhs


def to_xy(x):
    x = np.atleast_2d(x)
    return x @ VERT


def to_bary(px, py):
    y3 = py / VERT[0, 1]
    b = px - 0.5 * y3
    a = 1 - b - y3
    return np.stack([y3, a, b], axis=-1)


def equilibria(rhs):
    pts = [np.eye(3)[k] for k in range(3)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        s = np.linspace(0, 1, 801)
        vals = []
        for t in s:
            x = np.zeros(3); x[i], x[j] = t, 1 - t
            v = rhs(x)
            vals.append(v[i])
        vals = np.array(vals)
        for k in range(1, len(s) - 2):
            if np.sign(vals[k]) != np.sign(vals[k + 1]) and vals[k] != 0:
                lo, hi = s[k], s[k + 1]
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    x = np.zeros(3); x[i], x[j] = mid, 1 - mid
                    if np.sign(rhs(x)[i]) == np.sign(vals[k]):
                        lo = mid
                    else:
                        hi = mid
                x = np.zeros(3); x[i], x[j] = 0.5 * (lo + hi), 1 - 0.5 * (lo + hi)
                pts.append(x)
    f = lambda q: rhs(np.array([q[0], q[1], 1 - q[0] - q[1]]))[:2]
    for a, b in product(np.linspace(0.05, 0.9, 12), repeat=2):
        if a + b >= 0.97:
            continue
        q, info, ier, _ = fsolve(f, [a, b], full_output=True)
        x = np.array([q[0], q[1], 1 - q[0] - q[1]])
        if ier == 1 and x.min() > 1e-4 and np.abs(rhs(x)).max() < 1e-10:
            pts.append(x)
    out = []
    for x in pts:
        if all(np.abs(x - y).max() > 1e-4 for y in out):
            out.append(x)
    return out


def stable(rhs, x, h=1e-6):
    g = lambda q: rhs(np.array([q[0], q[1], 1 - q[0] - q[1]]))[:2]
    q = x[:2].copy()
    J = np.zeros((2, 2))
    for k in range(2):
        d = np.zeros(2); d[k] = h
        J[:, k] = (g(q + d) - g(q - d)) / (2 * h)
    ev = np.linalg.eigvals(J)
    return bool(np.all(ev.real < -1e-9))


def triangle(ax, labels=True):
    ax.add_patch(Polygon(VERT, closed=True, fc="none", ec=fs.INK2, lw=0.8, zorder=3))
    if labels:
        ax.text(*VERT[0] + [0, 0.045], "ACD", ha="center", va="bottom", fontsize=7.5)
        ax.text(*VERT[1] + [0, -0.045], "ADD", ha="center", va="top", fontsize=7.5)
        ax.text(*VERT[2] + [0, -0.045], "NDD", ha="center", va="top", fontsize=7.5)
    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(-0.13, VERT[0, 1] + 0.12)
    ax.set_aspect("equal")
    ax.axis("off")


def flow(ax, rhs, tint):
    n = 140
    gx, gy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, VERT[0, 1], n))
    B = to_bary(gx, gy)
    inside = (B >= -1e-9).all(-1)
    U = np.full(gx.shape, np.nan)
    V = np.full(gx.shape, np.nan)
    S = np.full(gx.shape, np.nan)
    for i, j in zip(*np.nonzero(inside)):
        d = rhs(np.clip(B[i, j], 0, 1)) @ VERT
        U[i, j], V[i, j] = d
        S[i, j] = np.hypot(*d)
    ax.add_patch(Polygon(VERT, closed=True, fc=tint, ec="none", zorder=0))
    ax.streamplot(gx, gy, U, V, density=0.85, color=fs.INK2, linewidth=0.55, arrowsize=0.6, broken_streamlines=True)
    for x in equilibria(rhs):
        px, py = to_xy(x)[0]
        if stable(rhs, x):
            ax.plot(px, py, "o", ms=4.5, mfc=fs.INK, mec=fs.INK, zorder=6, clip_on=False)
        else:
            ax.plot(px, py, "o", ms=3.8, mfc="white", mec=fs.INK, mew=0.9, zorder=6, clip_on=False)


DELTAS = (0.2, 0.6, 1.2)


def simplex_wm():
    fig, axes = plt.subplots(2, 3, figsize=(fs.WIDE_W, 4.35))
    tints = {1.0: "#eaf2fc", 0.0: "#fdeee7"}
    for r, (omega, row) in enumerate(((1.0, "Reward"), (0.0, "Punishment"))):
        for c, d in enumerate(DELTAS):
            ax = axes[r, c]
            p = e.params(delta=d, omega=omega, alpha=0.0, eta=0.05)
            flow(ax, make_rhs(p), tints[omega])
            triangle(ax)
            if r == 0:
                ax.text(0.5, VERT[0, 1] + 0.2, f"$\\delta={d:g}$", ha="center", va="bottom", fontsize=8.5)
            ax.text(-0.16, VERT[0, 1] + 0.12, "ABCDEF"[3 * r + c], fontsize=11, weight="bold", va="top")
        axes[r, 0].text(-0.3, 0.38, row, rotation=90, ha="center", va="center", fontsize=8.5)
    fig.subplots_adjust(wspace=0.05, hspace=0.12)
    save(fig, OUT1, "fig_simplex.png")


def lattice_loop():
    D = np.load(os.path.join(HERE, "data", "figdata.npz"))
    fr = D["ts_freq"][1500:4000]
    tri = fr[:, [6, 4, 0]]
    share = tri.sum(1)
    x = tri / share[:, None]
    k = 25
    sm = np.array([np.convolve(x[:, j], np.ones(k) / k, mode="valid") for j in range(3)]).T
    rhs = make_rhs(e.params(delta=0.0, omega=1.0, alpha=0.0, eta=0.0))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.45))
    flow(a1, rhs, "#f1f0ed")
    triangle(a1)
    triangle(a2)
    a2.add_patch(Polygon(VERT, closed=True, fc="#f1f0ed", ec="none", zorder=0))
    from scipy.integrate import solve_ivp
    sol = solve_ivp(lambda t, q: rhs(q), [0, 300], x.mean(0), dense_output=True, rtol=1e-8)
    path = to_xy(sol.sol(np.linspace(0, 300, 600)).T)
    a1.plot(path[:, 0], path[:, 1], color=fs.ORANGE, lw=1.6, zorder=5)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    for f in (0.3, 0.75):
        i = int(np.searchsorted(arc, f * arc[-1]))
        a1.annotate("", xy=path[i + 3], xytext=path[i], arrowprops=dict(arrowstyle="-|>", color=fs.ORANGE, lw=1.4,
                                                                         mutation_scale=10), zorder=6)
    a1.plot(*to_xy(x.mean(0))[0], "o", ms=3.5, color=fs.INK, zorder=7)
    xy = to_xy(sm)
    c = to_xy(x.mean(0))[0]
    a2.plot(xy[:, 0], xy[:, 1], color=fs.BLUE, lw=0.5, alpha=0.8)
    a2.plot(*c, "o", ms=3.0, color=fs.INK, zorder=5)
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.02
    box = [[lo[0] - pad, lo[1] - pad], [hi[0] + pad, lo[1] - pad], [hi[0] + pad, hi[1] + pad], [lo[0] - pad, hi[1] + pad]]
    a2.add_patch(Polygon(box, closed=True, fc="none", ec=fs.MUTED, lw=0.7, ls="--", zorder=4))
    a3.plot(xy[:, 0], xy[:, 1], color="#c9d8ec", lw=0.45, zorder=1)
    q = xy - c
    ev, U = np.linalg.eigh(np.cov(q.T))
    if np.linalg.det(U) < 0:
        U[:, 0] = -U[:, 0]
    wq = (q @ U) / np.sqrt(ev)
    phase = np.arctan2(wq[:, 1], wq[:, 0])
    nb = 40
    bins = np.linspace(-np.pi, np.pi, nb + 1)
    loop = np.array([xy[(phase >= bins[i]) & (phase < bins[i + 1])].mean(0) for i in range(nb)])
    loop = np.vstack([loop, loop[:1]])
    ang = np.unwrap(np.arctan2(wq[:, 1], wq[:, 0]))
    turns = (ang[-1] - ang[0]) / (2 * np.pi)
    if turns < 0:
        loop = loop[::-1]
    a3.plot(loop[:, 0], loop[:, 1], color=fs.BLUE, lw=1.8, zorder=3)
    for i in range(2, nb, 8):
        a3.annotate("", xy=loop[i + 1], xytext=loop[i], arrowprops=dict(arrowstyle="-|>", color=fs.BLUE, lw=1.2,
                                                                         mutation_scale=10), zorder=4)
    a3.plot(*c, "o", ms=3.5, color=fs.INK, zorder=5)
    a3.set_xlim(lo[0] - pad, hi[0] + pad)
    a3.set_ylim(lo[1] - pad, hi[1] + pad)
    a3.set_aspect("equal")
    for sp in a3.spines.values():
        sp.set_visible(True)
        sp.set_color(fs.MUTED)
        sp.set_linestyle("--")
    a3.set_xticks([])
    a3.set_yticks([])
    X0, X1, Y0, Y1 = lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad
    dx, dy = 0.02 * (X1 - X0), 0.015 * (Y1 - Y0)
    a3.text(0.5, 1.02, "\u2191 ACD", transform=a3.transAxes, fontsize=7.5, color=fs.INK2, ha="center", va="bottom")
    a3.text(0.0, -0.02, "\u2190 ADD", transform=a3.transAxes, fontsize=7.5, color=fs.INK2, ha="left", va="top")
    a3.text(1.0, -0.02, "NDD \u2192", transform=a3.transAxes, fontsize=7.5, color=fs.INK2, ha="right", va="top")
    fig.subplots_adjust(wspace=0.2, top=0.8, bottom=0.08)
    for ax, lab, ttl in ((a1, "A", "well-mixed"), (a2, "B", "lattice"), (a3, "C", "enlarged")):
        bb = ax.get_position()
        fig.text(bb.x0, 0.97, lab, fontsize=11, weight="bold", va="top", ha="left")
        fig.text(bb.x0 + 0.04, 0.965, ttl, fontsize=8.5, va="top", ha="left")
    print("share of the three strategies", share.mean().round(3), "turns", round(turns, 2),
          "mean", x.mean(0).round(3))
    save(fig, OUT2, "fig_lattice_simplex.png")


if __name__ == "__main__":
    fs.setup(box=True, scale=0.8)
    jobs = dict(transitions=transitions, simplex=simplex_wm, lattice=lattice_loop)
    for job in sys.argv[1:] or jobs:
        jobs[job]()
