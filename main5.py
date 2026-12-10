import os
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import make_figures as mf
import ctrl_analyze as pa
import p2_figures as p2
import figstyle as fs
from figstyle import plt

fs.setup(box=True, scale=0.8)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

NCD_COL = "#8e5fb5"
COOP = dict(color=fs.INK, lw=1.8, ls=(0, (4, 2)))
STRAT_LAB = {"ACD": "committed cooperators (ACD)", "ADD": "violators (ADD)",
             "NDD": "defectors (NDD)", "NCD": "non-committed cooperators (NCD)"}
INC_LS = {0.0: "-", 1.0: (0, (3.5, 1.8))}
INC_MK = {0.0: "o", 1.0: "s"}
INC_LAB = {0.0: "punishment", 1.0: "reward"}
DELTA_COL = {0.3: "#8a8985", 1.0: fs.INK}
STRUCT = {"base_lattice": ("lattice", "#009E73", "o"),
          "rr": ("random regular", "#56B4E9", "D"),
          "base_sf": ("scale-free", "#CC79A7", "s"),
          "sfrew": ("scale-free, rewired", "#E69F00", "v"),
          "sf_rscale": (r"scale-free, $r_g/g=0.6$", "#882255", "<"),
          "sf_norm": ("scale-free, payoff per group", "#999933", "P")}
YLIM = (-0.07, 1.07)


def frac_axis(ax, ticks=(0, 0.5, 1)):
    ax.set_ylim(*YLIM)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])


def alpha_axis(ax, lo=-0.03, hi=1.03):
    ax.set_xlim(lo, hi)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "", "0.5", "", "1"])


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
    fs.to_rgb(p)
    plt.close(fig)
    print("saved", name)


def strategies(ax, x, F, C, ncd=False):
    for name, idx in (("ACD", 6), ("ADD", 4), ("NDD", 0)):
        ax.plot(x, F[:, idx], "o-", color=fs.STRAT_COL[name], ms=3.2, lw=1.9)
    if ncd:
        ax.plot(x, F[:, 2], "o-", color=NCD_COL, ms=3.2, lw=1.9)
    ax.plot(x, C, **COOP)
    ax.set_ylabel("frequency")
    frac_axis(ax)


def strat_handles(ncd=False):
    names = ["ACD", "ADD", "NDD"] + (["NCD"] if ncd else [])
    h = [Line2D([], [], color=fs.STRAT_COL.get(n, NCD_COL), marker="o", ms=3.2, lw=1.9) for n in names]
    return h + [Line2D([], [], **COOP)], [STRAT_LAB[n] for n in names] + ["level of cooperation"]


def fig2():
    S = mf.D["snaps"]
    L = int(np.sqrt(S.shape[1]))
    fig = plt.figure(figsize=(fs.WIDE_W, 4.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.72, 1.0], hspace=0.5, wspace=0.42,
                          left=0.08, right=0.99, top=0.95, bottom=0.27)
    gtop = gs[0, :].subgridspec(1, 5, wspace=0.08)
    for j, k in enumerate((0, 2, 4, 6, 8)):
        ax = fig.add_subplot(gtop[0, j])
        ax.imshow(fs.strategy_image(S[k], L)[:50, :50], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
        ax.text(0.5, 1.03, f"t = {3000 + 25 * k} MCS", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8)
        if j == 0:
            ax.text(-0.03, 1.03, "A", transform=ax.transAxes, fontsize=11, weight="bold", ha="right",
                    va="bottom")
    R = mf.eps_runs()
    eps = np.unique(R["v"])
    F = np.array([R["freq_mean"][np.isclose(R["v"], e)].mean(0) for e in eps])
    C = np.array([R["C"][np.isclose(R["v"], e)].mean() for e in eps])
    e2, J = [], []
    for e in eps:
        ok = np.isclose(R["v"], e) & (R["lost"] < 0)
        if ok.any():
            e2.append(e); J.append(mf.ms(R["J"][ok]))
    e2, J = np.array(e2), np.array(J)
    aB, aC, aD = (fig.add_subplot(gs[1, j]) for j in range(3))
    shade = {1: fs.CYCLE_BG, 2: mf.ACD_NDD_BG, 3: mf.ACD_NCD_BG, 4: fs.LOST_BG}
    for ax in (aB, aC):
        ax.set_xlim(-0.03, 2.05); ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_xticklabels(["0", "", "1", "", "2"])
        mf.phases(ax, [0.025, 0.55, 1.325, 1.85], ["", "", "", "", ""], shade=shade)
        ax.set_xlabel(r"commitment cost $\epsilon$")
    strategies(aB, eps, F, C, ncd=True)
    fs.title(aB, "(b) strategies")
    aC.fill_between(e2, J[:, 0] - J[:, 1], J[:, 0] + J[:, 1], color=fs.INK, alpha=0.15, lw=0, zorder=2)
    aC.plot(e2, J[:, 0], "-", color=fs.INK, lw=1.9, zorder=3)
    aC.plot(e2, J[:, 0], "o", mfc="white", mec=fs.INK, mew=1.3, ms=3.6, zorder=4)
    aC.set_ylabel(r"circulation $J$ ($\times10^{-3}$)")
    aC.set_ylim(-0.9, 12.0); aC.set_yticks([0, 5, 10])
    fs.title(aC, "(c) circulation")
    lags = np.arange(-400, 401)
    xc = np.nanmean(mf.CC["xc"][mf.cc_case("eps", 0.3)], 0)
    for k, (p, q) in enumerate((("ACD", "ADD"), ("ADD", "NDD"), ("NDD", "ACD"))):
        i = np.nanargmax(xc[k])
        aD.plot(lags, xc[k], color=fs.STRAT_COL[p], lw=1.9)
        aD.plot(lags[i], xc[k][i], "o", color=fs.STRAT_COL[p], ms=4.2)
    aD.axvline(0, color=fs.MUTED, lw=1.0)
    aD.set_xlim(-150, 250); aD.set_ylim(-1.15, 1.15)
    aD.set_yticks([-1, 0, 1]); aD.set_xticks([-100, 0, 100, 200])
    aD.set_xlabel("time lag (MCS)"); aD.set_ylabel("correlation")
    fs.title(aD, "(d) order")
    h, l = strat_handles(ncd=True)
    h += [Patch(facecolor=c, edgecolor="none") for c in (fs.CYCLE_BG, mf.ACD_NDD_BG, mf.ACD_NCD_BG, fs.LOST_BG)]
    l += ["cycle", "ACD and NDD coexist", "ACD and NCD coexist", "cooperation lost"]
    fs.legend_below(fig, h, l, ncol=3, columnspacing=1.4)
    save(fig, "fig2_cycle.png")


def fig3():
    fig, axs = plt.subplots(3, 2, figsize=(fs.WIDE_W, 7.4))
    (aA, aB), (aC, aD), (aE, aF) = axs
    xa, F, C = mf._alpha_freq()
    strategies(aA, xa, F, C)
    alpha_axis(aA)
    mf.phases(aA, [0.575, 0.7875], ["", "", ""], shade={1: fs.CYCLE_BG, 2: fs.LOST_BG})
    fs.title(aA, r"(a) strategies, reward, $\delta=0.3$")
    for name, om in (("alpha_pun", 0.0), ("alpha_rew", 1.0)):
        R = mf.cc_route(name)
        x = np.array([r[0] for r in R]); J = np.array([r[4] for r in R])
        aB.fill_between(x, J[:, 0] - J[:, 1], J[:, 0] + J[:, 1], color=fs.INK, alpha=0.12, lw=0)
        aB.plot(x, J[:, 0], color=fs.INK, ls=INC_LS[om], marker=INC_MK[om], mfc="white", ms=3.6, lw=1.8)
    bJ = mf.CC["J"][mf.cc_case("eps", 0.3)].mean() * 1e3
    aB.axhline(bJ, color=fs.MUTED, lw=1.2, ls=":")
    alpha_axis(aB)
    aB.set_ylim(-0.9, 12.0); aB.set_yticks([0, 5, 10])
    aB.set_ylabel(r"circulation $J$ ($\times10^{-3}$)")
    fs.title(aB, r"(b) circulation, $\delta=0.3$")
    d = np.load(mf.budget_file())
    al = d["alpha"]
    for k, de in enumerate(d["delta"]):
        de = float(round(de, 3))
        if de not in DELTA_COL:
            continue
        for o, om in enumerate(d["omega"]):
            om = float(om)
            Cc = d["C"][k, o]
            m, sd = Cc.mean(1), Cc.std(1, ddof=1)
            aC.fill_between(al, m - sd, m + sd, color=DELTA_COL[de], alpha=0.12, lw=0)
            aC.plot(al, m, color=DELTA_COL[de], ls=INC_LS[om], lw=1.8)
    alpha_axis(aC); frac_axis(aC)
    aC.set_ylabel("level of cooperation")
    fs.title(aC, "(c) cooperation")
    b = pa.load("boundary")
    for de in (0.3, 1.0):
        for om in (0.0, 1.0):
            m = pa.sel(b, delta=de, omega=om)
            av = np.unique(b["par"][m, pa.K["alpha"]])
            p, ci = [], []
            for a in av:
                mm = m & np.isclose(b["par"][:, pa.K["alpha"]], a)
                k_, n_ = int((b["meas"][mm, 0] > 0.05).sum()), int(mm.sum())
                p.append(k_ / n_); ci.append(pa.wilson(k_, n_))
            ci = np.array(ci)
            aD.fill_between(av, ci[:, 0], ci[:, 1], color=DELTA_COL[de], alpha=0.12, lw=0)
            aD.plot(av, p, color=DELTA_COL[de], ls=INC_LS[om], marker=INC_MK[om], mfc="white", ms=3.6, lw=1.8)
    aD.set_xlim(0.76, 1.01); aD.set_xticks([0.8, 0.9, 1.0]); aD.set_xticklabels(["0.8", "0.9", "1"])
    frac_axis(aD)
    aD.set_ylabel("probability that\ncooperation is kept")
    fs.title(aD, "(d) near the loss of cooperation")
    for ax in (aC, aD):
        ax.set_xlabel(r"participation share $\alpha$")
    aA.set_xlabel(r"participation share $\alpha$"); aB.set_xlabel(r"participation share $\alpha$")
    lc = np.load("data/lattice_checks.npz")
    tg = np.linspace(0, 40000, 801)
    for a in [0.78, 0.7875, 0.80, 0.8125, 0.82]:
        col = mf.alpha_col(a)
        tt = lc[f"meta_text_{a:.4f}"]
        tt = np.where(tt < 0, np.inf, tt)
        Sv = (tt[None, :] > tg[:, None]).mean(1)
        aE.step(tg / 1e3, Sv, where="post", color=col, lw=1.6)
        aE.plot(tg[::80] / 1e3, Sv[::80], mf.ALPHA_MK[a], color=col, ms=3.6, ls="none")
        aE.plot([], [], mf.ALPHA_MK[a] + "-", color=col, ms=3.6, lw=1.6, label=rf"$\alpha={a:g}$")
    aE.set_xlim(-1, 41); frac_axis(aE)
    aE.set_xlabel(r"time ($10^3$ MCS)"); aE.set_ylabel("probability that\ncooperation is kept")
    fs.title(aE, r"(e) over time, $L=100$")
    rows = mf.lifetime_table(20000)
    al_all = sorted({a for a, _ in rows})
    for k, L in enumerate((50, 100, 141, 200, 283)):
        als = [a for a in al_all if (a, L) in rows]
        aF.plot(als, [1 - rows[(a, L)][0] for a in als], mf.SIZE_MK[k] + "-", color=mf.size_col(k, 5),
                ms=3.6, lw=1.6, label=f"$L={L}$")
    aF.set_xlim(0.77, 0.905); aF.set_xticks([0.8, 0.85, 0.9]); aF.set_xticklabels(["0.8", "0.85", "0.9"])
    frac_axis(aF)
    aF.set_xlabel(r"participation share $\alpha$"); aF.set_ylabel("probability that\ncooperation is kept")
    fs.title(aF, r"(f) after $2\times10^4$ MCS, by lattice size")
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    y = fs.snug_y(fig)
    for ax in (aE, aF):
        bb = ax.get_position()
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=((bb.x0 + bb.x1) / 2, y), handlelength=1.4, columnspacing=1.0,
                   labelspacing=0.25)
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    y = min(lg.get_window_extent(rr).y0 for lg in fig.legends)
    y = fig.transFigure.inverted().transform((0, y))[1] - 0.012
    h, l = strat_handles()
    h += [Patch(facecolor=fs.CYCLE_BG, edgecolor="none"), Patch(facecolor=fs.LOST_BG, edgecolor="none"),
          Line2D([], [], color=fs.MUTED, lw=1.2, ls=":")]
    l += ["cycle", "cooperation lost", "no institution"]
    h += [Line2D([], [], color=fs.INK, ls=INC_LS[0.0], marker="o", mfc="white", ms=3.6),
          Line2D([], [], color=fs.INK, ls=INC_LS[1.0], marker="s", mfc="white", ms=3.6),
          Line2D([], [], color=DELTA_COL[0.3], lw=2.4), Line2D([], [], color=DELTA_COL[1.0], lw=2.4)]
    l += ["punishment", "reward", r"budget $\delta=0.3$", r"budget $\delta=1$"]
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, y), frameon=False,
               handlelength=1.8, columnspacing=1.3)
    save(fig, "fig3_budget.png")


def fig4():
    fig, axs = plt.subplots(2, 2, figsize=(fs.WIDE_W, 4.6), sharex=True, sharey=True)
    Q = (("accept", dict(color=fs.STRAT_COL["ACD"], lw=1.9)),
         ("formed", dict(color=fs.STRAT_COL["ACD"], lw=1.9, ls=":")),
         ("coop", COOP),
         ("viol", dict(color=fs.STRAT_COL["ADD"], lw=1.9)))
    for r, name in enumerate(("base_lattice", "base_sf")):
        d = pa.load(name)
        for c, om in enumerate((0.0, 1.0)):
            ax = axs[r, c]
            for q, st in Q:
                al, v = pa.curve(d, 0.3, om, q)
                ax.plot(al, v[:, 0], **st)
            alpha_axis(ax); frac_axis(ax)
            fs.title(ax, f"({'abcd'[2 * r + c]}) {STRUCT[name][0]}, {INC_LAB[om]}")
            if r == 1:
                ax.set_xlabel(r"participation share $\alpha$")
            if c == 0:
                ax.set_ylabel("fraction")
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    h = [Line2D([], [], **st) for _, st in Q]
    fs.legend_below(fig, h, ["players who accept a commitment", "groups in which a commitment forms",
                             "level of cooperation", "violators among those who accept"], ncol=2)
    save(fig, "fig4_promises.png")


def struct_curves(ax, names, de, om):
    for n in names:
        d = pa.load(n)
        lab, col, mk = STRUCT[n]
        al, v = pa.curve(d, de, om)
        ax.fill_between(al, v[:, 0] - v[:, 1], v[:, 0] + v[:, 1], color=col, alpha=0.2, lw=0)
        ax.plot(al, v[:, 0], "-", color=col, marker=mk, mfc="white", ms=3.4, lw=1.8)


def fig5():
    fig, axs = plt.subplots(2, 2, figsize=(fs.WIDE_W, 5.0))
    (aA, aB), (aC, aD) = axs
    four = ("base_lattice", "rr", "base_sf", "sfrew")
    struct_curves(aA, four, 0.3, 0.0)
    struct_curves(aB, four, 0.3, 1.0)
    struct_curves(aC, ("base_lattice", "base_sf", "sf_rscale", "sf_norm"), 0.3, 0.0)
    fs.title(aA, r"(a) punishment, $\delta=0.3$")
    fs.title(aB, r"(b) reward, $\delta=0.3$")
    fs.title(aC, r"(c) scale-free controls, punishment")
    for ax in (aA, aB, aC):
        alpha_axis(ax); frac_axis(ax)
        ax.set_xlabel(r"participation share $\alpha$")
    aA.set_ylabel("level of cooperation"); aC.set_ylabel("level of cooperation")
    td = p2.threshold_data()
    for st, (col, mk, key) in {"well-mixed": (fs.INK, "^", None), "lattice": (STRUCT["base_lattice"][1], "o", None),
                               "scale-free": (STRUCT["base_sf"][1], "s", None)}.items():
        aD.plot(p2.TF, td["punishment"][st][:, 0], color=col, marker=mk, mfc="white", ms=4.2, lw=1.8)
    aD.set_xlim(-0.05, 1.05); aD.set_xticks([0, 0.5, 1]); aD.set_xticklabels(["0", "0.5", "1"]); frac_axis(aD)
    aD.set_xlabel(r"commitment threshold $\tau/G$"); aD.set_ylabel("level of cooperation")
    fs.title(aD, r"(d) threshold, punishment, $\alpha=0$")
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    order = ("base_lattice", "rr", "base_sf", "sfrew", "sf_rscale", "sf_norm")
    h = [Line2D([], [], color=STRUCT[n][1], marker=STRUCT[n][2], mfc="white", ms=3.4, lw=1.8) for n in order]
    l = [STRUCT[n][0] for n in order]
    h.append(Line2D([], [], color=fs.INK, marker="^", mfc="white", ms=4.2, lw=1.8)); l.append("well-mixed")
    fs.legend_below(fig, h, l, ncol=4, columnspacing=1.3)
    save(fig, "fig5_structure.png")


if __name__ == "__main__":
    jobs = dict(f2=fig2, f3=fig3, f4=fig4, f5=fig5)
    for j in sys.argv[1:] or jobs:
        jobs[j]()
