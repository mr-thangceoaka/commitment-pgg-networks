import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
fs.setup(box=True, scale=0.8)

A_IDX = [4, 5, 6, 7]
VIO_IDX = [4, 5]
CLASS_NAMES = ["committed cooperation", "non-committed cooperation", "empty commitment", "defection", "mixed"]
CLASS_COL = [fs.BLUE, fs.AQUA, fs.ORANGE, "#3b3a37", fs.OTHER_COL]
DELTAS = (0.3, 0.6, 1.0)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


lat = np.load("data/lattice_budget_dense.npz")
sf = np.load("data/sf_split_dense.npz")
la = lat["alpha"]
par = sf["par"]


def sf_sel(de, om, al):
    return (np.isclose(par[:, 1], de) & np.isclose(par[:, 2], om) & np.isclose(par[:, 3], al))


def lattice_series(d, o):
    C = lat["C"][d, o]
    fq = lat["freq"][d, o]
    lost = lat["lost"][d, o]
    com = fq[..., A_IDX].sum(-1)
    vio = fq[..., VIO_IDX].sum(-1) / np.maximum(com, 1e-12)
    return C, com, vio, lost


def sf_series(de, om):
    rows = []
    for al in la:
        m = sf_sel(de, om, al)
        fq = sf["freq"][m]
        com = fq[:, A_IDX].sum(1)
        vio = fq[:, VIO_IDX].sum(1) / np.maximum(com, 1e-12)
        cls = sf["cls"][m]
        rows.append((sf["real"][m], com, vio, cls))
    return rows


lines = []
lines.append("Best tested participation share (largest mean level of cooperation) for each structure, budget and incentive")
lines.append("structure  delta  incentive   best alpha  cooperation  alphas within 0.02 of best   P(cooperation kept) [95% Wilson]   runs")
for d, de in enumerate(DELTAS):
    for o, om in enumerate((0.0, 1.0)):
        inc = "punishment" if om == 0 else "reward"
        C, com, vio, lost = lattice_series(d, o)
        mC = C.mean(1)
        b = int(np.argmax(mC))
        near = la[mC >= mC[b] - 0.02]
        k = int((~lost[b]).sum()); n = lost.shape[1]
        lo, hi = wilson(k, n)
        lines.append(f"lattice    {de:4.1f}   {inc:10s}  {la[b]:6.3f}      {mC[b]:.3f}        {near.min():.3f} to {near.max():.3f}"
                     f"                 {k}/{n} [{lo:.2f}, {hi:.2f}]")
        rows = sf_series(de, om)
        mC = np.array([r[0].mean() for r in rows])
        b = int(np.argmax(mC))
        near = la[mC >= mC[b] - 0.02]
        cls = rows[b][3]
        k = int(np.isin(cls, [0, 1]).sum()); n = len(cls)
        lo, hi = wilson(k, n)
        lines.append(f"scalefree  {de:4.1f}   {inc:10s}  {la[b]:6.3f}      {mC[b]:.3f}        {near.min():.3f} to {near.max():.3f}"
                     f"                 {k}/{n} [{lo:.2f}, {hi:.2f}]  (networks ending in a cooperative state)")

lines.append("")
lines.append("Promises and delivery at alpha = 0.975 and 1 (fraction accepting the commitment, level of cooperation, violators among those accepting)")
for d, de in enumerate(DELTAS):
    for o, om in enumerate((0.0, 1.0)):
        C, com, vio, lost = lattice_series(d, o)
        rows = sf_series(de, om)
        for al in (0.9, 0.975, 1.0):
            i = int(np.argmin(abs(la - al)))
            lines.append(f"delta {de} omega {om} alpha {al}: lattice accept {com[i].mean():.2f} coop {C[i].mean():.2f} violators {vio[i].mean():.2f}"
                         f" | scale-free accept {rows[i][1].mean():.2f} coop {rows[i][0].mean():.2f} violators {rows[i][2].mean():.2f}"
                         f" empty-commitment networks {int((rows[i][3] == 2).sum())}/{len(rows[i][3])}")
open(os.path.join(OUT, "best_alpha_and_promises.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))


def promises_figure():
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True, sharey=True)
    for d, de in enumerate(DELTAS):
        for row, (name, getter) in enumerate((("lattice", None), ("scale-free", None))):
            ax = axs[row, d]
            for o, ls in ((0, "-"), (1, "--")):
                if row == 0:
                    C, com, vio, lost = lattice_series(d, o)
                    y = [com.mean(1), C.mean(1), vio.mean(1)]
                else:
                    rows = sf_series(de, (0.0, 1.0)[o])
                    y = [np.array([r[1].mean() for r in rows]), np.array([r[0].mean() for r in rows]),
                         np.array([r[2].mean() for r in rows])]
                for yy, col in zip(y, ("#CC79A7", "#009E73", "#3b3a37")):
                    ax.plot(la, yy, ls, color=col)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlim(0, 1)
            fs.title(ax, f"({'abcdef'[row * 3 + d]}) {name}, $\\delta$ = {de:g}")
            if row == 1:
                ax.set_xlabel("participation share $\\alpha$")
            if d == 0:
                ax.set_ylabel("fraction")
    fig.tight_layout()
    h = [Line2D([], [], color="#CC79A7"), Line2D([], [], color="#009E73"), Line2D([], [], color="#3b3a37"),
         Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", ls="--")]
    lab = ["players who accept the commitment", "level of cooperation", "violators among those who accept",
           "punishment", "reward"]
    fs.legend_below(fig, h, lab, ncol=3)
    fig.savefig(os.path.join(OUT, "fig_promises_delivery.png"), bbox_inches="tight", pad_inches=0.03)
    fs.to_rgb(os.path.join(OUT, "fig_promises_delivery.png"))
    plt.close(fig)


def probability_figure():
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True, sharey=True)
    for d, de in enumerate(DELTAS):
        ax = axs[0, d]
        for o, (col, lab) in enumerate(((fs.ORANGE, "punishment"), (fs.BLUE, "reward"))):
            C, com, vio, lost = lattice_series(d, o)
            n = lost.shape[1]
            k = (~lost).sum(1)
            ci = np.array([wilson(kk, n) for kk in k])
            ax.fill_between(la, ci[:, 0], ci[:, 1], color=col, alpha=0.2, lw=0)
            ax.plot(la, k / n, "-o", color=col, mfc="white", ms=2.5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0, 1)
        fs.title(ax, f"({'abc'[d]}) lattice, $\\delta$ = {de:g}")
        if d == 0:
            ax.set_ylabel("probability that\ncooperation is kept")
        ax = axs[1, d]
        rows = sf_series(de, 0.0)
        share = np.array([[np.mean(r[3] == c) for c in range(5)] for r in rows])
        ax.stackplot(la, share.T, colors=CLASS_COL, lw=0)
        ax.set_xlim(0, 1)
        fs.title(ax, f"({'def'[d]}) scale-free, $\\delta$ = {de:g}")
        ax.set_xlabel("participation share $\\alpha$")
        if d == 0:
            ax.set_ylabel("share of networks")
    fig.tight_layout()
    h = [Line2D([], [], color=fs.ORANGE), Line2D([], [], color=fs.BLUE)] + [Patch(color=c) for c in CLASS_COL]
    lab = ["punishment", "reward"] + CLASS_NAMES
    fs.legend_below(fig, h, lab, ncol=4)
    fig.savefig(os.path.join(OUT, "fig_outcome_probability.png"), bbox_inches="tight", pad_inches=0.03)
    fs.to_rgb(os.path.join(OUT, "fig_outcome_probability.png"))
    plt.close(fig)


promises_figure()
probability_figure()
