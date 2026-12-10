import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs
import overlap_audit
from figstyle import plt

overlap_audit.install()
fs.setup(box=True, scale=0.8)
S = np.load("data/wm_sim.npz")
W = np.load("data/wellmixed_split.npz")
T = np.load("data/wm_tau.npz")
C, par = S["C"], S["par"]
MK, SIM = "#8a8a8a", fs.INK
BCOL = (fs.ORD5[0], fs.ORD5[2], fs.ORD5[4])


def find(tau=4, delta=0.0, eps=0.3, omega=1.0, alpha=0.0):
    m = np.all(np.isclose(par, [tau, delta, eps, omega, alpha]), axis=1)
    return C[np.where(m)[0][0]]


fig = plt.figure(figsize=(fs.WIDE_W, 7.0))
gs = fig.add_gridspec(3, 6, hspace=0.75, wspace=1.1)
grid = np.round(np.arange(0, 1.0001, 0.2), 1)
ja = [int(np.argmin(np.abs(W["alpha"] - a))) for a in grid]
H_mk = W["map_b10"][:, ja]
H_sim = np.array([[find(delta=0.3, omega=o, alpha=a).mean() for a in grid] for o in grid])
for k, (M, ttl) in enumerate(((H_mk, "(a) rare mutations"), (H_sim, "(b) no mutation, simulated"))):
    ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3])
    im = ax.imshow(M, origin="lower", cmap=fs.SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.4, color=fs.text_on(M[i, j]))
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{a:g}" for a in grid])
    ax.set_yticks(range(6)); ax.set_yticklabels([f"{a:g}" for a in grid])
    ax.set_xlabel(r"participation share $\alpha$")
    ax.tick_params(length=0)
    if k == 0:
        ax.set_ylabel(r"reward share $\omega$")
    fs.title(ax, ttl)
tf = np.arange(6) / 5
for k, ttl in enumerate(("(c) no institution", "(d) punishment", "(e) reward")):
    ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
    if k == 0:
        mk = T["none"][:, 8]
        sim = np.array([find(tau=t, delta=0.0) for t in range(6)])
    else:
        o = k - 1
        mk = T["split"][:, o, 0, 8]
        sim = np.array([find(tau=t, delta=0.3, omega=float(o), alpha=0.0) for t in range(6)])
    m, se = sim.mean(1), sim.std(1, ddof=1) / np.sqrt(sim.shape[1])
    ax.plot(tf, mk, color=MK, ls="--", marker="^", ms=3.4, lw=1.1)
    ax.fill_between(tf, m - se, m + se, color=SIM, alpha=0.2, lw=0)
    ax.plot(tf, m, color=SIM, marker="o", ms=3.4, lw=1.2)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1]); ax.set_xticklabels(["0", "", "", "", "", "1"]); ax.set_ylim(-0.04, 1.06); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "", "0.5", "", "1"])
    ax.set_xlabel(r"threshold $\tau/G$")
    if k == 0:
        ax.set_ylabel("cooperation")
    fs.title(ax, ttl)
al = np.round(np.arange(0, 1.0001, 0.05), 2)
e = int(np.argmin(np.abs(W["eps2"] - 0.3)))
for o, ttl in ((0, "(f) punishment"), (1, "(g) reward")):
    ax = fig.add_subplot(gs[2, 3 * o:3 * o + 3])
    for k, de in enumerate((0.3, 0.6, 1.0)):
        ax.plot(W["alpha"], W["han_b10"][e, k, o], color=BCOL[k], ls="--", lw=1.1)
        sim = np.array([find(delta=de, eps=0.3, omega=float(o), alpha=float(a)) for a in al])
        ax.plot(al, sim.mean(1), color=BCOL[k], lw=1.3, marker="o", ms=2.5)
    ax.set_ylim(-0.04, 1.06); ax.set_xlabel(r"participation share $\alpha$"); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "", "0.5", "", "1"])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
    if o == 0:
        ax.set_ylabel("cooperation")
    fs.title(ax, ttl)
h = [Line2D([], [], color=MK, ls="--", marker="^", ms=3.4, lw=1.1),
     Line2D([], [], color=SIM, marker="o", ms=3.4, lw=1.2)]
h += [Line2D([], [], color=c, lw=1.4) for c in BCOL]
labs = ["rare mutations", "no mutation, simulated"] + [f"budget $\\delta={d:g}$" for d in (0.3, 0.6, 1.0)]
fs.legend_below(fig, h, labs, ncol=3, bbox_to_anchor=(0.5, 0.03), columnspacing=1.6)
fs.save(fig, "figS_wm_sim.png")
