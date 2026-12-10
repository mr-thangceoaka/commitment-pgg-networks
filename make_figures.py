import sys
import numpy as np
import figstyle as fs
from figstyle import plt
import overlap_audit

overlap_audit.install()

fs.setup(box=True, scale=0.8)
D = np.load("data/figdata.npz")
PAR = D["pt_par"]
COL = dict(a=1, om=2, de=3, ep=4, r=5, tau=6, seed=7)


def sel(g, **kw):
    m = PAR[:, 0] == g
    for k, v in kw.items():
        m &= np.isclose(PAR[:, COL[k]], v)
    return m


def ms(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


def fig_coop_vs_r():
    fig, ax = plt.subplots(figsize=(fs.COL_W, 2.45))
    for tau in [0, 1, 2, 4, 5, 3]:
        rs = np.unique(PAR[sel(4, tau=tau), COL["r"]])
        m = np.array([ms(D["pt_C"][sel(4, tau=tau, r=r)])[0] for r in rs])
        if tau == 3:
            ax.plot(rs, m, "s-", color=fs.ORD5[4], lw=2.0, ms=3.5, label=r"$\tau=3$", zorder=5)
        else:
            ax.plot(rs, m, "o-", color=fs.ORD5[0], lw=1.2, ms=2.8,
                    label=r"$\tau=0,1,2,4,5$" if tau == 0 else None)
    ax.set_xlabel("multiplication factor $r$")
    ax.set_ylabel("cooperation")
    ax.set_ylim(-0.02, 1.05); ax.set_xlim(2.95, 5.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "", "0.5", "", "1"])
    fs.ygrid(ax)
    fig.tight_layout()
    fs.legend_below(fig, *ax.get_legend_handles_labels(), ncol=2, columnspacing=1.5)
    fs.save(fig, "fig_coop_vs_r.png")


def fig_timeseries():
    fr, re_ = D["ts_freq"], D["ts_real"]
    t = np.arange(1, fr.shape[0] + 1)
    other = 1 - fr[:, [0, 4, 6]].sum(1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.45))
    for name, y in (("NDD", fr[:, 0]), ("ACD", fr[:, 6]), ("ADD", fr[:, 4])):
        a1.plot(t, y, color=fs.STRAT_COL[name], lw=1.1, label=name)
    a1.plot(t, other, color=fs.MUTED, lw=1.1, label="other")
    a1.plot(t, re_, color=fs.INK, lw=1.1, ls="--", label="cooperation")
    a1.set_xscale("log"); a1.set_xlim(1, t[-1]); a1.set_ylim(0, 1)
    a1.set_yticks([0, 0.25, 0.5, 0.75, 1]); a1.set_yticklabels(["0", "", "0.5", "", "1"])
    a1.set_xlabel("time (MCS)"); a1.set_ylabel("frequency")
    fs.ygrid(a1); fs.title(a1, "(a) the whole run")
    w = slice(1500, 4000)
    for name, idx in (("NDD", 0), ("ACD", 6), ("ADD", 4)):
        a2.plot(t[w], fr[w, idx], color=fs.STRAT_COL[name], lw=0.9)
    a2.set_xlim(1500, 4000); a2.set_ylim(0, 1)
    a2.set_yticks([0, 0.25, 0.5, 0.75, 1]); a2.set_yticklabels(["0", "", "0.5", "", "1"])
    a2.set_xlabel("time (MCS)")
    fs.ygrid(a2); fs.title(a2, "(b) the stationary state")
    fig.tight_layout(w_pad=1.5)
    fs.legend_below(fig, *a1.get_legend_handles_labels(), ncol=5, columnspacing=1.6)
    fs.save(fig, "fig_timeseries.png")


def fig_spatial():
    from matplotlib.patches import Patch
    S = D["snaps"]; L = int(np.sqrt(S.shape[1])); crop = 50
    pick = [0, 2, 4, 6, 8]
    fig, axes = plt.subplots(1, 5, figsize=(fs.WIDE_W, 1.72))
    for ax, k in zip(axes, pick):
        img = fs.strategy_image(S[k], L)[:crop, :crop]
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(fs.INK2); sp.set_linewidth(0.6)
        ax.set_title(f"t = {3000 + 25 * k} MCS", fontsize=8, pad=3)
    handles = [Patch(color=fs.STRAT_COL[n], label=lab) for n, lab in
               (("ACD", "ACD (committed cooperator)"), ("ADD", "ADD (violator)"),
                ("NDD", "NDD (defector)"))] + [Patch(color=fs.OTHER_COL, label="other")]
    fig.subplots_adjust(wspace=0.06, left=0.005, right=0.995, top=0.88, bottom=0.12)
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, fs.snug_y(fig, 0.06)),
               handlelength=1.0, columnspacing=1.4)
    fs.save(fig, "cycle_spatial_snapshots.png")


def phases(ax, bounds, labels, y=0.975, x0=None, x1=None, shade=None, lost_label=None):
    from matplotlib.transforms import blended_transform_factory
    lo, hi = ax.get_xlim()
    lo = lo if x0 is None else x0; hi = hi if x1 is None else x1
    edges = [lo] + list(bounds) + [hi]
    shade = shade or {}
    for k, col in shade.items():
        ax.axvspan(edges[k], edges[k + 1], color=col, lw=0, zorder=0)
    for k, b in enumerate(bounds, start=1):
        if k - 1 not in shade and k not in shade:
            ax.axvline(b, ls=(0, (2, 2)), color=fs.MUTED, lw=0.8, zorder=1)
    ax.set_xlim(lo, hi)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for (l, r), lab in zip(zip(edges[:-1], edges[1:]), labels):
        if lab:
            ax.text((l + r) / 2, y, lab, transform=tr, ha="center", va="top", fontsize=6.8,
                    color=fs.INK2, linespacing=1.05)
    if lost_label:
        ax.text((edges[-2] + hi) / 2, 0.5, lost_label, transform=tr, ha="center", va="center",
                rotation=90, fontsize=6.8, color=fs.INK2)


def series(ax, x, m, s, color=None):
    color = color or fs.INK
    x, m, s = map(np.asarray, (x, m, s))
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.13, lw=0, zorder=2)
    ax.plot(x, m, "-", color=color, lw=1.9, zorder=3)
    ax.plot(x, m, "o", mfc="white", mec=color, mew=1.3, ms=4.0, zorder=4)


def composition(ax, x, F, C):
    for name, idx in (("ACD", 6), ("ADD", 4), ("NDD", 0)):
        ax.plot(x, F[:, idx], "o-", color=fs.STRAT_COL[name], ms=3.4, lw=1.9, label=name)
    ax.plot(x, C, color=fs.INK, lw=1.8, ls=(0, (4, 2)), label="cooperation")
    ax.set_ylabel("frequency"); ax.set_ylim(-0.03, 1.16)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])


def strat_handles(extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=fs.STRAT_COL[n], marker="o", ms=3.4, lw=1.9, label=n)
         for n in ("ACD", "ADD", "NDD")]
    h += [Line2D([], [], color=c, marker="o", ms=3.4, lw=1.9, label=n) for n, c in extra]
    h.append(Line2D([], [], color=fs.INK, lw=1.8, ls=(0, (4, 2)), label="cooperation"))
    return h


def strat_legend(fig, y=1.06, extra=(), regimes=(), ncol=None):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = strat_handles(extra)
    for lab, col in regimes:
        if col == "baseline":
            h.append(Line2D([], [], ls="--", color=fs.MUTED, lw=1.2, label=lab))
        else:
            h.append(Patch(facecolor=col, edgecolor="none", label=lab))
    if fs.SNUG and y == 0.0:
        y = fs.snug_y(fig)
    fig.legend(handles=h, loc="upper center", ncol=ncol or len(h), bbox_to_anchor=(0.5, y),
               handlelength=2.0, columnspacing=1.4)


def baseline(ax, val, txt=None, x=0.99, dy=0.02):
    ax.axhline(val, ls="--", color=fs.MUTED, lw=1.2, zorder=1)
    if txt is None:
        return
    ax.text(x, val + dy, txt, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=6.8, color=fs.INK2)


def eps_runs():
    m0 = (CC["kind"] == "route") & (CC["name"] == "eps")
    X = np.load("data/checks_eps.npz")
    ev = np.concatenate([CC["v"][m0], X["par"][:, 4]])
    out = dict(v=ev)
    for k in ("C", "A", "lost", "freq_mean"):
        out[k] = np.concatenate([CC[k][m0], X[k]])
    out["J"] = np.concatenate([CC["J"][m0].mean(1), X["J"].mean(1)]) * 1e3
    return out


ACD_NDD_BG = "#e6edf6"
ACD_NCD_BG = "#e2f1ea"


def fig_eps():
    R = eps_runs()
    eps = np.unique(R["v"])
    F = np.array([R["freq_mean"][np.isclose(R["v"], e)].mean(0) for e in eps])
    C = np.array([R["C"][np.isclose(R["v"], e)].mean() for e in eps])
    e2, J, A = [], [], []
    for e in eps:
        ok = np.isclose(R["v"], e) & (R["lost"] < 0)
        if ok.any():
            e2.append(e); J.append(ms(R["J"][ok])); A.append(ms(R["A"][ok]))
    e2, J, A = np.array(e2), np.array(J), np.array(A)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.7), sharex=True)
    for ax in (a1, a2, a3):
        ax.set_xlim(-0.03, 2.05); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_xticklabels(["0", "", "1", "", "2"])
    composition(a1, eps, F, C)
    a1.plot(eps, F[:, 2], "o-", color=fs.AQUA, ms=2.6, lw=1.2)
    series(a2, e2, J[:, 0], J[:, 1])
    a2.set_ylabel(r"circulation $J$ ($\times10^{-3}$)"); a2.set_ylim(-0.5, 12.5)
    series(a3, e2, A[:, 0], A[:, 1])
    a3.set_ylabel("oscillation size $A$"); a3.set_ylim(-0.004, 0.118)
    for ax, ttl in zip((a1, a2, a3), ("(a) strategies", "(b) circulation", "(c) oscillation size")):
        fs.title(ax, ttl)
        phases(ax, [0.025, 0.55, 1.325, 1.85], ["", "", "", "", ""],
               shade={1: fs.CYCLE_BG, 2: ACD_NDD_BG, 3: ACD_NCD_BG, 4: fs.LOST_BG})
    a2.set_xlabel(r"commitment cost $\epsilon$")
    fig.tight_layout(w_pad=1.0)
    strat_legend(fig, 0.0, extra=(("NCD", fs.AQUA),), ncol=4,
                 regimes=(("cycle", fs.CYCLE_BG), ("ACD and NDD coexist", ACD_NDD_BG),
                          ("ACD and NCD coexist", ACD_NCD_BG), ("cooperation lost", fs.LOST_BG)))
    fs.save(fig, "fig_eps_sensitivity.png")


def fig_finitesize():
    d = np.load("data/finitesize.npz")
    Ls = d["Ls"].astype(float); A = d["ampL"]; X = d["xiL"]
    m = Ls >= 48
    Ls, A, X = Ls[m], A[m], X[m]
    Am, As = A.mean(1), A.std(1, ddof=1)
    Xm, Xs = X.mean(1), X.std(1, ddof=1)
    a = ((1 / Ls) @ Am) / ((1 / Ls) @ (1 / Ls))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.3))
    LL = np.array([40, 240])
    a1.plot(LL, a / LL, color=fs.MUTED, lw=1.2, ls="--", label=r"slope $-1$ ($A\propto 1/L$)")
    a1.fill_between(Ls, np.maximum(Am - As, 1e-3), Am + As, color=fs.INK, alpha=0.15, lw=0)
    a1.plot(Ls, Am, "o", color=fs.INK, mfc="white", mew=1.1, ms=3.8, label="simulation")
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xticks([50, 100, 200]); a1.set_xticklabels(["50", "100", "200"])
    a1.set_yticks([0.02, 0.05, 0.1]); a1.set_yticklabels(["0.02", "0.05", "0.1"])
    a1.minorticks_off(); a1.set_xlim(40, 240); a1.set_ylim(0.012, 0.12)
    a1.set_xlabel("lattice side $L$"); a1.set_ylabel("oscillation size $A$")
    fs.title(a1, "(a) oscillation size")
    a2.fill_between(Ls, Xm - Xs, Xm + Xs, color=fs.INK, alpha=0.15, lw=0)
    a2.plot(Ls, Xm, "o-", color=fs.INK, mfc="white", mew=1.1, ms=3.8, lw=1.4)
    a2.set_xscale("log"); a2.set_xticks([50, 100, 200]); a2.set_xticklabels(["50", "100", "200"])
    a2.minorticks_off(); a2.set_xlim(40, 240)
    a2.set_ylim(0, 4); a2.set_xlabel("lattice side $L$")
    a2.set_ylabel(r"cluster size $\xi$ (sites)")
    fs.title(a2, "(b) cluster size")
    for ax in (a1, a2):
        fs.ygrid(ax)
    fig.tight_layout(w_pad=2)
    bb = a1.get_position()
    fs.legend_below(fig, *a1.get_legend_handles_labels(), ncol=2, x=(bb.x0 + bb.x1) / 2)
    fs.save(fig, "fig_finitesize.png")


def _alpha_data():
    lc = np.load("data/lattice_checks.npz")
    alphas = np.unique(PAR[sel(1), COL["a"]])
    rows = []
    m0 = sel(0, a=0.0, de=0.3)
    rows.append((0.0, D["pt_C"][m0], D["pt_A"][m0], None))
    for a in alphas:
        m = sel(1, a=a)
        C, A, sd = D["pt_C"][m], D["pt_A"][m], PAR[m, COL["seed"]].astype(int)
        surv = None
        key = f"meta_text_{a:.4f}"
        if key in lc.files:
            t = lc[key]
            alive = (t < 0) | (t >= 8000)
            s_alive = alive[sd - 1]
            surv = A[s_alive] if s_alive.sum() >= 3 else None
        rows.append((a, C, A, surv))
    base = D["pt_A"][sel(0, a=0.0, de=0.0)]
    return rows, base


CC = np.load("data/cycle_controls.npz") if __import__("os").path.exists(
    "data/cycle_controls.npz") else None
ROUTE_STYLE = {
    "alpha_rew": (r"budget split $\alpha$, reward", fs.BLUE, "o"),
    "alpha_pun": (r"budget split $\alpha$, punishment", fs.ORANGE, "s"),
    "eps": (r"maintenance cost $\epsilon$, no institution", fs.AQUA, "^"),
    "delta": (r"compliance budget $\delta$ ($\alpha=0$)", "#3b3a37", "D"),
    "r": (r"multiplication factor $r$, no institution", "#8a5cc2", "v"),
}


def cc_route(name, alive_only=True):
    m0 = (CC["kind"] == "route") & (CC["name"] == name)
    out = []
    for v in np.unique(CC["v"][m0]):
        m = m0 & np.isclose(CC["v"], v)
        ok = m & (CC["lost"] < 0) if alive_only else m
        if ok.sum() == 0:
            continue
        J = CC["J"][ok].mean(1) * 1e3
        out.append((v, ms(CC["C"][ok]), ms(CC["A"][ok]), ms(CC["xi"][ok]), ms(J), ok.sum()))
    return out


def cc_case(name, v, L=100):
    if name in ROUTE_STYLE:
        return (CC["kind"] == "route") & (CC["name"] == name) & np.isclose(CC["v"], v) & \
               (CC["lost"] < 0)
    return (CC["kind"] == "size") & (CC["name"] == name) & (CC["L"] == L)


def _alpha_freq():
    al = np.unique(PAR[sel(1), COL["a"]])
    F = [D["pt_freq"][sel(0, a=0.0, de=0.3)].mean(0)]
    C = [D["pt_C"][sel(0, a=0.0, de=0.3)].mean()]
    for a in al:
        F.append(D["pt_freq"][sel(1, a=a)].mean(0)); C.append(D["pt_C"][sel(1, a=a)].mean())
    return np.r_[0.0, al], np.array(F), np.array(C)


def fig_ampalpha():
    rows, base = _alpha_data()
    al = np.array([r[0] for r in rows])
    A = np.array([ms(r[2]) for r in rows])
    R = cc_route("alpha_rew")
    ra = np.array([x[0] for x in R]); rJ = np.array([x[4] for x in R])
    b = cc_case("eps", 0.3)
    bJ = CC["J"][b].mean() * 1e3
    xa, F, C = _alpha_freq()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.7), sharex=True)
    for ax in (a1, a2, a3):
        ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "", "0.5", "", "1"])
    composition(a1, xa, F, C)
    baseline(a2, bJ)
    series(a2, ra, rJ[:, 0], rJ[:, 1])
    a2.set_ylabel(r"circulation $J$ ($\times10^{-3}$)"); a2.set_ylim(-0.5, 12.5)
    baseline(a3, base.mean())
    lo = al <= 0.7751
    series(a3, al[lo], A[lo, 0], A[lo, 1])
    a3.set_ylabel("oscillation size $A$"); a3.set_ylim(-0.005, 0.16)
    for ax, ttl in zip((a1, a2, a3), ("(a) strategies", "(b) circulation", "(c) oscillation size")):
        fs.title(ax, ttl)
        phases(ax, [0.575, 0.7875], ["", "", ""], shade={1: fs.CYCLE_BG, 2: fs.LOST_BG})
    a2.set_xlabel(r"participation share $\alpha$")
    fig.tight_layout(w_pad=1.0)
    strat_legend(fig, 0.0, ncol=4, regimes=(("no institution", "baseline"), ("cycle", fs.CYCLE_BG),
                                             ("cooperation lost", fs.LOST_BG)))
    fs.save(fig, "fig_amplitude_vs_alpha.png")


def fig_cycle_lattice():
    lags = np.arange(-400, 401)
    b = cc_case("eps", 0.3)
    xc = np.nanmean(CC["xc"][b], 0)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.6),
                                     gridspec_kw=dict(width_ratios=[1, 1, 1.12]))
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.30, top=0.88, wspace=0.55)
    pairs = [("ACD", "ADD", fs.BLUE), ("ADD", "NDD", fs.ORANGE), ("NDD", "ACD", "#3b3a37")]
    for k, (p, q, col) in enumerate(pairs):
        i = np.nanargmax(xc[k])
        a1.plot(lags, xc[k], color=col, lw=2.0, label=f"{p} then {q}, peak at {lags[i]}")
        a1.plot(lags[i], xc[k][i], "o", color=col, ms=4.5)
    a1.axvline(0, color=fs.MUTED, lw=1.0)
    a1.set_xlim(-150, 250); a1.set_ylim(-1.05, 1.05)
    a1.set_yticks([-1, 0, 1]); a1.set_xticks([-100, 0, 100, 200])
    a1.set_xlabel("time lag (MCS)"); a1.set_ylabel("correlation")
    fs.title(a1, "(a) order of strategies")
    cases = [("eps", 0.3, "no institution", fs.ORD5[2]),
             ("alpha_rew", 0.75, r"$\alpha=0.75$", fs.ORD5[3]),
             ("alpha_rew", 0.0, r"$\alpha=0$ (compliance)", fs.MUTED)]
    for name, v, lab, col in cases:
        acf = np.nanmean(CC["acf"][cc_case(name, v)], 0)
        a2.plot(np.arange(len(acf)), acf, color=col, lw=2.0, label=lab)
    a2.axhline(0, color=fs.MUTED, lw=1.0)
    a2.set_xlim(0, 400); a2.set_ylim(-0.75, 1.05); a2.set_xticks([0, 100, 200, 300, 400])
    a2.set_xticklabels(["0", "", "200", "", "400"]); a2.set_yticks([-0.5, 0, 0.5, 1])
    a2.set_xlabel("time lag (MCS)"); a2.set_ylabel("autocorrelation")
    fs.title(a2, "(b) regular oscillations")
    edges = ["ACD\n\u2193\nADD", "ADD\n\u2193\nNDD", "NDD\n\u2193\nACD"]
    x = np.arange(3); wdt = 0.27
    for k, (name, v, lab, col) in enumerate(cases):
        J = CC["J"][cc_case(name, v)].mean(0) * 1e3
        a3.bar(x + (k - 1) * wdt, J, wdt, color=col, label=lab)
        for xi, Ji in zip(x + (k - 1) * wdt, J):
            if abs(Ji) < 0.05:
                a3.text(xi, 0.2, "0", ha="center", va="bottom", color=col)
    a3.set_xticks(x); a3.set_xticklabels(edges)
    a3.tick_params(axis="x", length=0)
    a3.set_xlim(-0.5, 2.5)
    a3.set_ylabel(r"net flow ($\times10^{-3}$)"); a3.set_ylim(0, 12); a3.set_yticks([0, 5, 10])
    fs.title(a3, "(c) flows around the loop")
    p1, p2, p3 = a1.get_position(), a2.get_position(), a3.get_position()
    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=1, frameon=False,
               bbox_to_anchor=((p1.x0 + p1.x1) / 2, fs.snug_y(fig)), handlelength=1.6, labelspacing=0.25)
    fig.legend(*a2.get_legend_handles_labels(), loc="upper center", ncol=1, frameon=False,
               bbox_to_anchor=((p2.x0 + p3.x1) / 2, fs.snug_y(fig)), handlelength=1.6, labelspacing=0.25)
    fs.save(fig, "fig_cycle_lattice.png")


ROUTES4 = {
    "alpha_rew": (r"participation share $\alpha$, reward", fs.ORD5[0], "o"),
    "alpha_pun": (r"participation share $\alpha$, punishment", fs.ORD5[4], "s"),
    "eps": (r"cost $\epsilon$, no institution", fs.ORD5[2], "^"),
    "r": (r"multiplication factor $r$, no institution", fs.ORD5[3], "v"),
}


def alpha_col(a):
    from matplotlib import cm
    return cm.Purples(0.3 + 0.7 * (a - 0.78) / (0.85 - 0.78))


ALPHA_MK = {0.78: "o", 0.7875: "s", 0.8: "^", 0.8125: "D", 0.82: "v", 0.825: "v", 0.85: "P"}
SIZE_MK = ("o", "s", "^", "D", "v")


def size_col(k, n):
    from matplotlib import cm
    return cm.Greens(0.35 + 0.65 * k / max(n - 1, 1))


def fig_routes():
    fig, axs = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.45))
    for name, (lab, col, mk) in ROUTES4.items():
        R = [x for x in cc_route(name) if np.isfinite(x[3][0])]
        if name == "r":
            R = [x for x in R if x[0] <= 3.5]
        C = np.array([x[1][0] for x in R])
        for ax, k in zip(axs, (3, 2)):
            y = np.array([x[k] for x in R])
            ax.fill_between(C, y[:, 0] - y[:, 1], y[:, 0] + y[:, 1], color=col, alpha=0.15, lw=0)
            ax.errorbar(C, y[:, 0], yerr=None, fmt=mk + "-", color=col, ms=3.2, lw=1.3,
                        capsize=1.2, label=lab)
    axs[0].set_ylabel(r"cluster size $\xi$ (sites)"); axs[0].set_ylim(0, 8.8)
    axs[1].set_ylabel("oscillation size $A$"); axs[1].set_ylim(0, 0.115)
    for ax, ttl in zip(axs, ("(a) cluster size", "(b) oscillation size")):
        ax.set_xlabel("cooperation"); ax.set_xlim(0, 0.8)
        fs.title(ax, ttl); fs.ygrid(ax)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.0)
    fs.legend_below(fig, h, l, ncol=2, columnspacing=2.0)
    fs.save(fig, "fig_routes.png")


def lifetime_table(tcut):
    rows = {}
    for fn in ("data/lifetime_size.npz", "data/lifetime_size_ext.npz"):
        if not __import__("os").path.exists(fn):
            continue
        d = np.load(fn)
        for i, a in enumerate(d["alphas"]):
            for j, L in enumerate(d["Ls"]):
                t = d["t_lost"][i, j]
                tt = np.where(t < 0, np.inf, t).astype(float)
                rows[(round(float(a), 4), int(L))] = (np.mean(tt <= tcut), np.median(tt),
                                                      int(d["tmax"]), len(t))
    return rows


def fig_metastable():
    lc = np.load("data/lattice_checks.npz")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.45))
    tg = np.linspace(0, 40000, 801)
    for a in [0.78, 0.7875, 0.80, 0.8125, 0.82]:
        col = alpha_col(a)
        t = lc[f"meta_text_{a:.4f}"]
        tt = np.where(t < 0, np.inf, t)
        Sv = (tt[None, :] > tg[:, None]).mean(1)
        a1.step(tg / 1e3, Sv, where="post", color=col, lw=1.5)
        a1.plot(tg[::80] / 1e3, Sv[::80], ALPHA_MK[a], color=col, ms=3.5, ls="none")
        a1.plot([], [], ALPHA_MK[a] + "-", color=col, ms=3.5, lw=1.5, label=rf"$\alpha={a:g}$")
    a1.set_xlim(0, 40); a1.set_ylim(0, 1.03)
    a1.set_yticks([0, 0.25, 0.5, 0.75, 1]); a1.set_yticklabels(["0", "", "0.5", "", "1"])
    a1.set_xlabel(r"time ($10^3$ MCS)"); a1.set_ylabel("share of runs cooperating")
    fs.ygrid(a1); fs.title(a1, r"(a) lattice $100\times100$")
    rows = lifetime_table(20000)
    al_all = sorted({a for a, _ in rows})
    for k, L in enumerate((50, 100, 141, 200, 283)):
        col = size_col(k, 5)
        als = [a for a in al_all if (a, L) in rows]
        sh = [rows[(a, L)][0] for a in als]
        a2.plot(als, sh, SIZE_MK[k] + "-", color=col, ms=3.5, lw=1.5, label=f"$L={L}$")
    a2.set_xlabel(r"participation share $\alpha$")
    a2.set_ylabel(r"share of runs losing cooperation")
    a2.set_ylim(0, 1.03); a2.set_xlim(0.77, 0.905)
    a2.set_yticks([0, 0.25, 0.5, 0.75, 1]); a2.set_yticklabels(["0", "", "0.5", "", "1"])
    fs.ygrid(a2); fs.title(a2, r"(b) loss within $2\times10^4$ MCS")
    fig.tight_layout(w_pad=2.0)
    y = fs.snug_y(fig)
    for ax, nc in ((a1, 3), (a2, 3)):
        bb = ax.get_position()
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=nc, frameon=False,
                   bbox_to_anchor=((bb.x0 + bb.x1) / 2, y), handlelength=1.2, columnspacing=0.8,
                   labelspacing=0.25)
    fs.save(fig, "fig_metastable.png")


def fig_si_transition():
    lc = np.load("data/lattice_checks.npz")
    rows_a, _ = _alpha_data()
    al = np.array([r[0] for r in rows_a]); A = np.array([ms(r[2]) for r in rows_a])
    sv = np.array([(r[0], *ms(r[3])) for r in rows_a if r[3] is not None and r[0] >= 0.75])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.5))
    z = (al >= 0.745) & (al <= 0.825)
    a1.fill_between(al[z], A[z, 0] - A[z, 1], A[z, 0] + A[z, 1], color=fs.INK2, alpha=0.15, lw=0)
    a1.plot(al[z], A[z, 0], "o-", color=fs.INK2, ms=3, lw=1.3, label="all runs")
    a1.fill_between(sv[:, 0], sv[:, 1] - sv[:, 2], sv[:, 1] + sv[:, 2], color=fs.ORD5[0], alpha=0.18, lw=0)
    a1.plot(sv[:, 0], sv[:, 1], "D-", mfc="white", mec=fs.ORD5[0], color=fs.ORD5[0], mew=1.0, ms=3, lw=1.3,
            label="still cycling")
    a1.set_xlim(0.745, 0.825); a1.set_ylim(0, 0.25)
    a1.set_xlabel(r"participation share $\alpha$"); a1.set_ylabel("oscillation size $A$")
    a1.set_xticks([0.75, 0.8]); a1.set_yticks([0, 0.1, 0.2])
    LB = dict(loc="upper center", ncol=1, handlelength=1.4, labelspacing=0.25, frameon=False)
    fs.ygrid(a1); fs.title(a1, "(a) near the transition")
    t = lc["meta_text_0.8000"]
    m = sel(1, a=0.80)
    sd = PAR[m, COL["seed"]].astype(int); Cw = D["pt_C"][m]
    tt = t[sd - 1]
    groups = [("lost before", (tt >= 0) & (tt < 5000), fs.INK2),
              ("lost during", (tt >= 5000) & (tt < 8000), fs.ORD5[4]),
              ("still cycling", (tt < 0) | (tt >= 8000), fs.ORD5[0])]
    bins = np.linspace(0, 0.18, 19)
    bottom = np.zeros(len(bins) - 1)
    for lab, msk, col in groups:
        h, _ = np.histogram(Cw[msk], bins)
        a2.bar(bins[:-1], h, width=np.diff(bins) * 0.9, bottom=bottom, align="edge",
               color=col, edgecolor="white", lw=0.6, label=f"{lab} ({msk.sum()})")
        bottom += h
    a2.set_xlim(-0.004, 0.18); a2.set_ylim(0, bottom.max() * 1.15)
    a2.set_xlabel("cooperation"); a2.set_ylabel("number of runs")
    a2.set_xticks([0, 0.1])
    fs.ygrid(a2); fs.title(a2, r"(b) 48 runs, $\alpha=0.8$")
    rows = lifetime_table(20000)
    L_all = sorted({L for _, L in rows})
    for a in (0.8, 0.8125, 0.825, 0.85):
        col = alpha_col(a)
        Ls = [L for L in L_all if (a, L) in rows]
        med = np.array([rows[(a, L)][1] for L in Ls])
        ok = np.isfinite(med)
        a3.plot(np.array(Ls)[ok], med[ok], ALPHA_MK[a] + "-", color=col, ms=3.5, lw=1.4, label=rf"$\alpha={a:g}$")
        if (~ok).any():
            a3.plot(np.array(Ls)[~ok], [rows[(a, L)][2] for L in np.array(Ls)[~ok]], "^",
                    color=col, ms=5, mfc="white", mew=1.1)
    a3.set_xscale("log"); a3.set_yscale("log")
    a3.set_xticks([50, 100, 200])
    a3.set_xticklabels(["50", "100", "200"])
    a3.minorticks_off(); a3.set_ylim(50, 3e7); a3.set_yticks([1e2, 1e4, 1e6])
    a3.set_xlabel("lattice side $L$"); a3.set_ylabel("median lifetime (MCS)")
    fs.ygrid(a3); fs.title(a3, "(c) cycling lifetime")
    fig.tight_layout(w_pad=0.8)
    y = fs.snug_y(fig)
    for ax, kw in ((a1, LB), (a2, LB), (a3, dict(LB, ncol=2, columnspacing=0.6, handlelength=1.0))):
        bb = ax.get_position()
        fig.legend(*ax.get_legend_handles_labels(), bbox_to_anchor=((bb.x0 + bb.x1) / 2, y), **kw)
    fs.save(fig, "figS_transition.png")


def fig_heatmap():
    al = np.unique(PAR[sel(2), COL["a"]]); om = np.unique(PAR[sel(2), COL["om"]])
    G = np.array([[D["pt_C"][sel(2, a=a, om=o)].mean() for a in al] for o in om])
    W = np.load("data/wellmixed_split.npz")
    ja = [int(np.argmin(np.abs(W["alpha"] - a))) for a in al]
    jo = [int(np.argmin(np.abs(W["omega"] - o))) for o in om]
    H = W["map_b10"][np.ix_(jo, ja)]
    fig, axs = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.6))
    for ax, M, ttl in zip(axs, (G, H), ("(a) lattice", "(b) well-mixed population")):
        im = ax.imshow(M, origin="lower", cmap=fs.SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
        for i in range(len(om)):
            for j in range(len(al)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color=fs.text_on(M[i, j]))
        ax.set_xticks(range(len(al))); ax.set_xticklabels([f"{a:g}" for a in al])
        ax.set_yticks(range(len(om))); ax.set_yticklabels([f"{o:g}" for o in om])
        ax.set_xlabel(r"participation share $\alpha$")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        fs.title(ax, ttl)
    axs[0].set_ylabel(r"reward share $\omega$")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("cooperation"); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2)
    fs.save(fig, "fig_alpha_omega_heatmap.png")


def budget_file():
    import os
    return "data/lattice_budget_dense.npz" if os.path.exists("data/lattice_budget_dense.npz")         else "data/lattice_budget.npz"


def fig_budget():
    d = np.load(budget_file())
    al = d["alpha"]
    me = max(1, int(round(0.1 / (al[1] - al[0]))))
    fig, axs = plt.subplots(1, 2, figsize=(fs.WIDE_W, 3.3), sharey=True)
    for o, (ax, ttl) in enumerate(zip(axs, (r"(a) punishment ($\omega=0$)",
                                            r"(b) reward ($\omega=1$)"))):
        for col, mk, k in zip((fs.ORD5[0], fs.ORD5[2], fs.ORD5[4]), ("o", "s", "^"), range(3)):
            C = d["C"][k, o]
            m, sd = C.mean(1), C.std(1, ddof=1)
            ax.fill_between(al, m - sd, m + sd, color=col, alpha=0.18, lw=0)
            ax.plot(al, m, "-", color=col, lw=2.0, marker=mk, ms=3.0,
                    label=rf"$\delta={d['delta'][k]:g}$")
        ax.set_xlabel(r"participation share $\alpha$"); ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
        fs.title(ax, ttl); fs.ygrid(ax)
    axs[0].set_ylabel("cooperation"); axs[0].set_ylim(0, 1.05)
    axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1]); axs[0].set_yticklabels(["0", "", "0.5", "", "1"])
    fig.tight_layout(w_pad=1.5)
    h, l = axs[0].get_legend_handles_labels()
    fs.legend_below(fig, h, l, ncol=3, title="per-capita budget", title_fontsize=8.5,
                    columnspacing=2.4)
    fs.save(fig, "fig_budget.png")


def fig_si_wm_budget():
    W = np.load("data/wellmixed_split.npz")
    h = W["han_b10"]
    e = int(np.argmin(np.abs(W["eps2"] - 0.3)))
    fig, axs = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.3), sharey=True)
    for o, (ax, ttl) in enumerate(zip(axs, ("(a) punishment ($\\omega=0$)",
                                            "(b) reward ($\\omega=1$)"))):
        for col, k in zip((fs.ORD5[0], fs.ORD5[2], fs.ORD5[4]), range(3)):
            ax.plot(W["alpha"], h[e, k, o], "o-", color=col, ms=2.8, lw=1.5,
                    label=rf"$\delta={W['delta2'][k]:g}$")
        ax.set_xlabel(r"participation share $\alpha$"); ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
        fs.title(ax, ttl); fs.ygrid(ax)
    axs[0].set_ylabel("cooperation"); axs[0].set_ylim(0, 1.05)
    axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1]); axs[0].set_yticklabels(["0", "", "0.5", "", "1"])
    fig.tight_layout(w_pad=1.5)
    h, l = axs[0].get_legend_handles_labels()
    fs.legend_below(fig, h, l, ncol=3, title="per-capita budget", title_fontsize=8.5, columnspacing=2.4)
    fs.save(fig, "figS_wm_budget.png")


def aaai_dists():
    from reproduce_aaai2016 import matrix_no_commitment, matrix_no_punishment, markov_stationary
    from scenario_c import matrix_c, build_transition_matrix, stationary_distribution
    R, T, P, S = 3.0, 4.0, 0.0, -1.0
    e1 = e2 = 1.0; d1 = d2 = 3.0; beta, N = 0.1, 100
    a = markov_stationary(matrix_no_commitment(R, S, T, P, e1, d1), N, beta) * 100
    b = markov_stationary(matrix_no_punishment(R, S, T, P, e2, d2), N, beta) * 100
    c = stationary_distribution(build_transition_matrix(
        matrix_c(R, S, T, P, e1, d1, e2, d2), N, beta)) * 100
    return [("(a) no commitment", ["CP", "C", "D", "AP"], a),
            ("(b) no punishment", ["COM", "C", "D", "FAKE", "FREE"], b),
            ("(c) commitment and punishment",
             ["COM", "C", "D", "CP", "AP", "FREE-AP", "FAKE-AP"], c)]


def fig_repro_aaai():
    panels = aaai_dists()
    coop = {"CP", "C", "COM"}
    fig, axes = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.2), sharey=True,
                             gridspec_kw=dict(width_ratios=[4, 5, 7]))
    for ax, (ttl, names, v) in zip(axes, panels):
        x = np.arange(len(names))
        ax.bar(x, v, 0.68, color=[fs.BLUE if n in coop else fs.ORANGE for n in names])
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("-", "-\n") for n in names], fontsize=7)
        ax.set_xlim(-0.6, len(names) - 0.4)
        fs.ygrid(ax); fs.title(ax, ttl)
    axes[0].set_ylabel("stationary frequency (%)"); axes[0].set_ylim(0, 75)
    from matplotlib.patches import Patch
    axes[2].legend(handles=[Patch(color=fs.BLUE, label="cooperative"),
                            Patch(color=fs.ORANGE, label="defective")], loc="upper left")
    fig.tight_layout(w_pad=0.8)
    fs.save(fig, "fig_repro_aaai.png")


def fig_repro_amc6():
    from matplotlib.patches import Patch
    ts, cfg = D["amc6_t"], D["amc6_cfg"]; L = int(np.sqrt(cfg.shape[1]))
    fig, axes = plt.subplots(1, 4, figsize=(fs.WIDE_W, 2.05))
    for ax, t, c in zip(axes, ts, cfg):
        ax.imshow(fs.strategy_image(c, L), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(fs.INK2); sp.set_linewidth(0.6)
        ax.set_title(f"t = {t} MCS", fontsize=8, pad=3)
    handles = [Patch(color=fs.STRAT_COL[n], label=n) for n in ("ACD", "ADD", "NDD")] + \
              [Patch(color=fs.OTHER_COL, label="other")]
    fig.subplots_adjust(wspace=0.05, left=0.005, right=0.995, top=0.9, bottom=0.02)
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, fs.snug_y(fig)),
               handlelength=1.0, columnspacing=1.6, frameon=False)
    fs.save(fig, "fig_repro_amc6.png")


def fig_repro_phase():
    rs = np.unique(PAR[sel(5), COL["r"]]); ds = np.unique(PAR[sel(5), COL["de"]])
    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDE_W, 2.45), sharey=True)
    for ax, om, ttl in zip(axes, (0.0, 1.0), (r"(a) punishment ($\omega=0$)",
                                              r"(b) reward ($\omega=1$)")):
        G = np.array([[D["pt_C"][sel(5, om=om, de=d, r=r)].mean() for r in rs] for d in ds])
        dr, dd = rs[1] - rs[0], ds[1] - ds[0]
        im = ax.pcolormesh(np.append(rs - dr / 2, rs[-1] + dr / 2),
                           np.append(ds - dd / 2, ds[-1] + dd / 2), G,
                           cmap=fs.SEQ_CMAP, vmin=0, vmax=1, shading="flat")
        ax.set_xlabel("multiplication factor $r$")
        fs.title(ax, ttl + r", $\tau=4$")
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel(r"per-capita budget $\delta$")
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("cooperation"); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2)
    fs.save(fig, "fig_repro_phase.png")


def summary():
    out = []
    def e(s=""):
        out.append(s); print(s)
    def nseed(g):
        return len(np.unique(PAR[sel(g), COL["seed"]]))
    e(f"=== Fig coop vs r (realised cooperation, {nseed(4)} seeds) ===")
    for tau in range(6):
        rs = np.unique(PAR[sel(4, tau=tau), COL["r"]])
        e(f" tau={tau}: " + " ".join(f"{r:g}:{D['pt_C'][sel(4, tau=tau, r=r)].mean():.2f}" for r in rs))
    e(" tau=3 composition / most anti-correlated pair among strategies >5%:")
    for r in (3.5, 3.6, 3.8, 4.0, 4.6):
        m = sel(4, tau=3, r=r)
        F = D["pt_freq"][m].mean(0); Cm = np.nanmean(D["pt_corr"][m], 0)
        top = [k for k in np.argsort(F)[::-1] if F[k] > 0.05]
        best = min(((Cm[a, b], a, b) for a in top for b in top if a < b), default=(np.nan, 0, 0))
        e(f"  r={r}: " + ", ".join(f"{fs.NAMES[k]} {F[k]:.2f}" for k in top) +
          f" | most negative corr {fs.NAMES[best[1]]}-{fs.NAMES[best[2]]} {best[0]:.2f}")
    e("\n=== key runs (20 seeds) ===")
    for lab, kw in (("baseline", dict(a=0.0, de=0.0)), ("compliance a=0", dict(a=0.0, de=0.3)),
                    ("a=0.75", dict(a=0.75, de=0.3))):
        m = sel(0, **kw)
        c = D["pt_corr"][m][:, 6, 0]
        e(f" {lab}: C {ms(D['pt_C'][m])[0]:.3f}+/-{ms(D['pt_C'][m])[1]:.3f}  Cj {D['pt_Cj'][m].mean():.3f}"
          f"  A {ms(D['pt_A'][m])[0]:.4f}+/-{ms(D['pt_A'][m])[1]:.4f}  corr(ACD,NDD) {np.nanmean(c):.2f}+/-{np.nanstd(c, ddof=1):.2f}")
    sr = np.load("data/stats_raw.npz")
    e(f" amplitude identical to stats_raw.npz: base {np.allclose(np.sort(sr['base_A']), np.sort(D['pt_A'][sel(0, a=0.0, de=0.0)]))}"
      f", comp {np.allclose(np.sort(sr['comp_A']), np.sort(D['pt_A'][sel(0, a=0.0, de=0.3)]))}"
      f", peak {np.allclose(np.sort(sr['peak_A']), np.sort(D['pt_A'][sel(0, a=0.75, de=0.3)]))}")
    e("\n=== alpha sweep (omega=1, delta=0.3) ===")
    rows, base = _alpha_data()
    for a, C, A, sv in rows:
        e(f" a={a:.4f}: C {C.mean():.3f}+/-{C.std(ddof=1):.3f}  A {A.mean():.4f}+/-{A.std(ddof=1):.4f}"
          + (f"  A_cycling {sv.mean():.4f}+/-{sv.std(ddof=1):.4f} (n={len(sv)})" if sv is not None else ""))
    e("\n=== loss of cooperation near the transition (48 runs, 4e4 MCS; lattice_checks) ===")
    lc = np.load("data/lattice_checks.npz")
    for a in lc["meta_alphas"]:
        t = lc[f"meta_text_{a:.4f}"]
        ts = np.sort(t[t >= 0])
        med = (f"{np.median(np.where(t < 0, np.inf, t)):.0f}" if (t >= 0).mean() > 0.5
               else ">= 4e4")
        e(f" a={a:.4f}: lost by 8e3 {np.mean((t >= 0) & (t < 8000)):.2f}, by 4e4 "
          f"{np.mean(t >= 0):.2f}, median lifetime {med} MCS")
    e("\n=== eps sweep (6 seeds) ===")
    for de in (0.0, 0.3):
        for ep in np.unique(PAR[sel(3), COL["ep"]]):
            m = sel(3, ep=ep, de=de)
            e(f" delta={de} eps={ep:.1f}: C {ms(D['pt_C'][m])[0]:.3f}+/-{ms(D['pt_C'][m])[1]:.3f}"
              f"  A {ms(D['pt_A'][m])[0]:.4f}+/-{ms(D['pt_A'][m])[1]:.4f}")
    e(f"\n=== alpha x omega ({nseed(2)} seeds, rows omega 0..1, cols alpha 0..1): C / A ===")
    al = np.unique(PAR[sel(2), COL["a"]]); om = np.unique(PAR[sel(2), COL["om"]])
    for o in om:
        e(f" omega={o:.1f}: " + " ".join(f"{D['pt_C'][sel(2, a=a, om=o)].mean():.2f}/"
                                       f"{D['pt_A'][sel(2, a=a, om=o)].mean():.3f}" for a in al))
    e(f"\n=== r x delta (tau=4, {nseed(5)} seeds) ===")
    rs = np.unique(PAR[sel(5), COL["r"]])
    for om in (0.0, 1.0):
        for d in np.unique(PAR[sel(5), COL["de"]]):
            e(f" omega={om:.0f} delta={d:.2f}: " + " ".join(
                f"{D['pt_C'][sel(5, om=om, de=d, r=r)].mean():.2f}" for r in rs))
    e("   r grid: " + " ".join(f"{r:g}" for r in rs))
    e("\n=== stationarity, 1e5 MCS (C_early, C_late, A_early, A_late) ===")
    for n in np.unique(D["long_name"]):
        v = D["long_vals"][D["long_name"] == n]
        e(f" {n}: " + "  ".join(f"{x:.4f}" for x in v.mean(0)) +
          f"   max |dC| {np.abs(v[:, 1] - v[:, 0]).max():.4f}  max |dA/A| {np.abs(v[:, 3] / v[:, 2] - 1).max():.3f}")
    e("\n=== initial committer fraction (realised C, 4 seeds) ===")
    for n in np.unique(D["ic_name"]):
        e(f" {n}: " + "  ".join(f"f={f}: {D['ic_C'][(D['ic_name'] == n) & (D['ic_frac'] == f)].mean():.3f}"
                              for f in (0.1, 0.5, 0.9)))
    e("\n=== AMC Fig. 6 prepared bands (eps=0) ===")
    for t, c in zip(D["amc6_t"], D["amc6_cfg"]):
        e(f" t={t}: NDD {(c == 0).mean():.2f} ADD {(c == 4).mean():.2f} ACD {(c == 6).mean():.2f}"
          f" other {1 - ((c == 0) | (c == 4) | (c == 6)).mean():.2f}")
    e("\n=== AAAI-2016 stationary distributions (%) ===")
    for ttl, names, v in aaai_dists():
        e(f" {ttl}: " + ", ".join(f"{n} {x:.1f}" for n, x in zip(names, v)))
    if CC is not None:
        e("\n=== cycle measures along routes (cycle_controls; runs that kept cooperation) ===")
        e(" route      value   C      A       xi     J(x1e-3)  n")
        for name in ("alpha_rew", "alpha_pun", "eps", "eps_comp", "delta", "r"):
            for v, C, A, X, J, n in cc_route(name):
                e(f" {name:9s} {v:6.4f}  {C[0]:.3f}  {A[0]:.4f}  {X[0]:5.2f}  {J[0]:6.2f}+/-{J[1]:.2f}  {n}")
        e(" lags / spectrum / acf (mean over runs):")
        lags = np.arange(-400, 401)
        for name, v in (("eps", 0.3), ("alpha_rew", 0.75), ("alpha_rew", 0.0)):
            m = cc_case(name, v)
            xc = np.nanmean(CC["xc"][m], 0)
            pk = [int(lags[np.nanargmax(xc[k])]) for k in range(3)]
            psd = CC["psd"][m].mean(0); k = np.argmax(psd[1:]) + 1
            acf = np.nanmean(CC["acf"][m], 0); i1 = int(np.argmin(acf))
            e(f"  {name} {v}: peak lags {pk} (sum {sum(pk)}), spectral peak period "
              f"{1 / CC['fq'][k]:.0f} MCS (x{psd[k] / psd[1]:.1f} lowest freq), acf min "
              f"{acf[i1]:.2f} at {i1} MCS, composition "
              + " ".join(f"{fs.NAMES[j]} {f:.3f}" for j, f in enumerate(CC['freq_mean'][m].mean(0)) if f > 0.005))
        for name in ("baseline", "compliance", "alpha0.75"):
            for L in (50, 100, 200):
                m = cc_case(name, None, L)
                e(f"  size {name} L={L}: C {CC['C'][m].mean():.3f} A {CC['A'][m].mean():.4f} "
                  f"AL {CC['A'][m].mean() * L:.2f} xi {np.nanmean(CC['xi'][m]):.2f} "
                  f"J {CC['J'][m].mean() * 1e3:.2f} lost {(CC['lost'][m] >= 0).sum()}")
    import os
    for fn in ("data/lifetime_size.npz", "data/lifetime_size_ext.npz"):
        if not os.path.exists(fn):
            continue
        ls = np.load(fn)
        e(f"\n=== loss of cooperation vs lattice size ({len(ls['seeds'])} runs, up to {int(ls['tmax'])} MCS) ===")
        for i, a in enumerate(ls["alphas"]):
            for j, L in enumerate(ls["Ls"]):
                t = ls["t_lost"][i, j]
                med = np.median(np.where(t < 0, np.inf, t))
                e(f" alpha={a:.4f} L={L:3d}: lost by 8e3 {np.mean((t >= 0) & (t < 8000)):.2f}"
                  f"  by end of run {np.mean(t >= 0):.2f}  median "
                  + (f"{med:.0f}" if np.isfinite(med) else f">={int(ls['tmax'])}"))
    with open("results/figdata_summary.txt", "w") as fh:
        fh.write("\n".join(out) + "\n")


def fig_si_eps_examples():
    from matplotlib.patches import Patch
    E = np.load("data/checks_examples.npz")
    L = int(np.sqrt(E["snaps"].shape[2])); crop = 50; pick = [0, 4, 8, 12]
    fig = plt.figure(figsize=(fs.WIDE_W, 5.3))
    gs = fig.add_gridspec(3, 5, width_ratios=[2.3, 1, 1, 1, 1], wspace=0.06, hspace=0.42,
                          left=0.075, right=0.995, top=0.95, bottom=0.13)
    for row, ep in enumerate(E["eps"]):
        fr, re_ = E["ts_freq"][row], E["ts_real"][row]
        t = np.arange(1, fr.shape[0] + 1)
        ax = fig.add_subplot(gs[row, 0])
        for name, idx in (("NDD", 0), ("ACD", 6), ("ADD", 4)):
            ax.plot(t, fr[:, idx], color=fs.STRAT_COL[name], lw=1.0)
        ax.plot(t, 1 - fr[:, [0, 4, 6]].sum(1), color=fs.MUTED, lw=1.0)
        ax.plot(t, re_, color=fs.INK, lw=1.0, ls="--")
        ax.set_xscale("log"); ax.set_xlim(1, t[-1]); ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "", "0.5", "", "1"])
        ax.set_ylabel("frequency"); fs.ygrid(ax)
        if row == 2:
            ax.set_xlabel("time (MCS)")
        fs.title(ax, rf"({'abc'[row]}) $\epsilon={ep:g}$")
        for c, k in enumerate(pick):
            a = fig.add_subplot(gs[row, c + 1])
            a.imshow(fs.strategy_image(E["snaps"][row, k], L)[:crop, :crop],
                     interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_color(fs.INK2); sp.set_linewidth(0.6)
            a.set_title(f"t = {3000 + 25 * k} MCS", fontsize=7.5, pad=2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=fs.STRAT_COL[n], lw=1.4, label=n) for n in ("ACD", "ADD", "NDD")]
    h += [Line2D([], [], color=fs.MUTED, lw=1.4, label="other"),
          Line2D([], [], color=fs.INK, lw=1.2, ls="--", label="cooperation")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.8, columnspacing=1.4)
    fs.save(fig, "figS_eps_examples.png")


def fig_si_tau():
    d = np.load("data/checks_tau.npz")
    taus = d["taus"]; P = d["noinst_par"]
    cols = ["#56B4E9", "#E69F00", "#CC79A7", "#009E73", "#0072B2", "#D55E00"]
    fig = plt.figure(figsize=(fs.WIDE_W, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1, 1], wspace=0.75, left=0.075, right=0.99,
                          top=0.8, bottom=0.17)
    a0 = fig.add_subplot(gs[0])
    Cm = [ms(d["noinst_C"][P[:, 0] == t]) for t in taus]
    Jm = [d["noinst_J"][P[:, 0] == t].mean() * 1e3 for t in taus]
    a0.bar(taus - 0.18, [c[0] for c in Cm], 0.36, color=fs.INK2, label="cooperation")
    a0.tick_params(axis="y", right=False)
    a0b = a0.twinx()
    a0b.bar(taus + 0.18, Jm, 0.36, color="white", edgecolor=fs.INK, hatch="////", lw=0.8,
            label=r"circulation $J$")
    a0.set_ylim(0, 0.42); a0b.set_ylim(0, 15)
    a0.set_xticks(taus); a0.set_xlabel(r"threshold $\tau$"); a0.set_ylabel("cooperation")
    a0b.set_ylabel(r"circulation $J$ ($\times10^{-3}$)")
    a0b.spines["right"].set_visible(True)
    h = [plt.Rectangle((0, 0), 1, 1, color=fs.INK2),
         plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=fs.INK, hatch="////", lw=0.8)]
    fs.title(a0, "(a) no institution"); fs.ygrid(a0)
    axs = [fig.add_subplot(gs[1]), fig.add_subplot(gs[2])]
    for o, (ax, ttl) in enumerate(zip(axs, ("(b) punishment ($\\omega=0$)",
                                            "(c) reward ($\\omega=1$)"))):
        for t, tau in enumerate(taus):
            C = d["C"][t, o]
            ax.errorbar(d["alpha"], C.mean(1), yerr=C.std(1, ddof=1), fmt="o-",
                        color=cols[t], ms=2.8, lw=1.4 if tau != 4 else 2.2, capsize=1.0,
                        label=rf"$\tau={tau}$")
        ax.set_xlabel(r"participation share $\alpha$"); ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "", "0.5", "", "1"]); fs.title(ax, ttl); fs.ygrid(ax)
    axs[0].set_ylabel("cooperation")
    xm = (axs[0].get_position().x0 + axs[1].get_position().x1) / 2
    fs.legend_below(fig, *axs[1].get_legend_handles_labels(), ncol=3, x=xm, columnspacing=1.2)
    b0 = a0.get_position()
    fs.legend_below(fig, h, ["cooperation", r"circulation $J$"], ncol=1, x=(b0.x0 + b0.x1) / 2)
    fs.save(fig, "figS_tau.png")


FIGS = dict(coopr=fig_coop_vs_r, timeseries=fig_timeseries, spatial=fig_spatial,
            eps=fig_eps, finitesize=fig_finitesize, cyclelattice=fig_cycle_lattice,
            ampalpha=fig_ampalpha, routes=fig_routes,
            metastable=fig_metastable, heatmap=fig_heatmap, budget=fig_budget,
            amc6=fig_repro_amc6, phase=fig_repro_phase, si_eps_examples=fig_si_eps_examples, si_tau=fig_si_tau,
            si_transition=fig_si_transition, si_wm_budget=fig_si_wm_budget, summary=summary)

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
