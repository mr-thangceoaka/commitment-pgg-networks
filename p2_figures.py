import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import figstyle as fs
import overlap_audit

overlap_audit.install()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
ALPHA = np.round(np.arange(0, 1.0001, 0.1), 1)
TF = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
STRUCT_COL = {"well-mixed": fs.INK, "lattice": "#009E73", "scale-free": "#CC79A7"}
STRUCT_MK = {"well-mixed": "^", "lattice": "o", "scale-free": "s"}
INC = ((0.0, "punishment", fs.ORANGE, "o"), (1.0, "reward", fs.BLUE, "s"))


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fs.to_rgb(path)
    plt.close(fig)
    print("saved", name)


def sf_mean(d, **cond):
    par, real = d["par"], d["real"]
    cols = dict(tf=0, de=1, om=2, al=3)
    m = np.ones(len(real), bool)
    for k, v in cond.items():
        m &= np.abs(par[:, cols[k]] - v) < 1e-9
    return real[m].mean(), real[m].std() / np.sqrt(m.sum())


def sf_budget():
    Lf = "data/lattice_budget_dense.npz" if os.path.exists("data/lattice_budget_dense.npz") else "data/lattice_budget.npz"
    Sf = "data/sf_split_dense.npz" if os.path.exists("data/sf_split_dense.npz") else "data/sf_split.npz"
    L = np.load(Lf)
    S = np.load(Sf)
    la = L["alpha"]
    sa = np.unique(np.round(S["par"][:, 3], 4))
    fig, axes = plt.subplots(2, 3, figsize=(fs.WIDE_W, 4.3), sharex=True, sharey=True)
    for i, de in enumerate(L["delta"]):
        o_idx = {float(om): o for o, om in enumerate(L["omega"])}
        for r, struct in enumerate(("lattice", "scale-free")):
            ax = axes[r, i]
            for om, name, col, mk in INC:
                if struct == "lattice":
                    x = la
                    c = L["C"][i, o_idx[om]]
                    m, se = c.mean(-1), c.std(-1, ddof=1) / np.sqrt(c.shape[-1])
                else:
                    x = sa
                    sm = np.array([sf_mean(S, de=de, om=om, al=a) for a in sa])
                    m, se = sm[:, 0], sm[:, 1]
                me = max(1, int(round(0.1 / (x[1] - x[0]))))
                ax.fill_between(x, m - se, m + se, color=col, alpha=0.2, lw=0)
                ax.plot(x, m, color=col, lw=2.0, marker=mk, ms=3.0, label=name)
            ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.06)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
            ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
            fs.title(ax, f"({'abcdef'[3 * r + i]}) {struct}, $\\delta={de:g}$")
    axes[1, 1].set_xlabel(r"participation share $\alpha$")
    for ax in axes[:, 0]:
        ax.set_ylabel("cooperation")
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    fs.legend_below(fig, *axes[0, 0].get_legend_handles_labels(), ncol=2)
    save(fig, "fig_sf_budget.png")


def threshold_data():
    W = np.load("data/wm_tau.npz")
    R = np.load("data/checks_tau.npz", allow_pickle=True)
    Sn = np.load("data/sf_none.npz")
    St = np.load("data/sf_tau.npz")
    out = {}
    lat_none = np.array([R["noinst_C"][R["noinst_par"][:, 0] == t].mean() for t in range(6)])
    out["none"] = {"well-mixed": W["none"][:, 8], "lattice": lat_none,
                   "scale-free": np.array([sf_mean(Sn, tf=t)[0] for t in TF])}
    for o, name in ((0, "punishment"), (1, "reward")):
        out[name] = {"well-mixed": W["split"][:, o, :, 8], "lattice": R["C"][:, o].mean(-1),
                     "scale-free": np.array([[sf_mean(St, tf=t, om=float(o), al=a)[0] for a in ALPHA] for t in TF])}
    return out


def threshold_lines():
    d = threshold_data()
    fig, axes = plt.subplots(1, 3, figsize=(fs.WIDE_W, 2.2), sharey=True)
    for ax, (key, title), lab in zip(axes, (("none", "no institution"), ("punishment", r"punishment, $\alpha=0$"),
                                            ("reward", r"reward, $\alpha=0$")), "abc"):
        for st, col in STRUCT_COL.items():
            y = d[key][st] if key == "none" else d[key][st][:, 0]
            ax.plot(TF, y, color=col, lw=2.0, marker=STRUCT_MK[st], ms=5.0, label=st)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.04, 1.06)
        fs.title(ax, f"({lab}) {title}")
    axes[0].set_ylabel("cooperation")
    axes[1].set_xlabel(r"commitment threshold $\tau/G$")
    fig.tight_layout(w_pad=0.8)
    fs.legend_below(fig, *axes[0].get_legend_handles_labels(), ncol=3)
    save(fig, "fig_threshold.png")


def threshold_maps():
    d = threshold_data()
    fig, axes = plt.subplots(2, 3, figsize=(fs.WIDE_W, 4.3), sharex=True, sharey=True)
    for r, key in enumerate(("punishment", "reward")):
        for c, st in enumerate(STRUCT_COL):
            ax = axes[r, c]
            im = ax.imshow(d[key][st], origin="lower", aspect="auto", cmap=fs.SEQ_CMAP, vmin=0, vmax=1,
                           extent=[-0.05, 1.05, -0.1, 1.1], interpolation="nearest")
            fs.title(ax, f"({'abcdef'[3 * r + c]}) {st}")
            ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1]); ax.set_yticklabels(["0", "", "", "", "", "1"])
            if r == 1 and c == 1:
                ax.set_xlabel(r"participation share $\alpha$")
            if c == 0:
                ax.set_ylabel(key + "\n" + r"threshold $\tau/G$")
    fig.subplots_adjust(hspace=0.35, wspace=0.12, right=0.86)
    cax = fig.add_axes([0.885, 0.11, 0.02, 0.77])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(["0", "0.5", "1"])
    cb.set_label("cooperation")
    save(fig, "fig_threshold_alpha.png")

if __name__ == "__main__":
    fs.setup(box=True, scale=0.8)
    jobs = dict(budget=sf_budget, lines=threshold_lines, maps=threshold_maps)
    for job in sys.argv[1:] or jobs:
        jobs[job]()
