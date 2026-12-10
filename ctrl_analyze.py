import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
fs.setup(box=True, scale=0.8)
KEYS = ["kind", "n", "rscale", "norm", "mu", "delta", "omega", "alpha", "net", "init", "hubs", "sweeps"]
K = {k: i for i, k in enumerate(KEYS)}
A_IDX, VIO_IDX = [4, 5, 6, 7], [4, 5]
CLASSES = ["committed cooperation", "non-committed cooperation", "empty commitment", "defection", "mixed"]
lines = []


def load(name):
    p = f"data/ctrl_{name}.npz"
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sel(d, **kw):
    m = np.ones(len(d["par"]), bool)
    for k, v in kw.items():
        m &= np.isclose(d["par"][:, K[k]], v)
    return m


def curve(d, de, om, q="coop"):
    al = np.round(np.arange(0, 1.0001, 0.05), 2)
    out = []
    for a in al:
        m = sel(d, delta=de, omega=om, alpha=a)
        if q == "coop":
            v = d["meas"][m, 0]
        elif q == "formed":
            v = d["meas"][m, 1]
        elif q == "accept":
            v = d["freq"][m][:, A_IDX].sum(1)
        elif q == "accept_w":
            v = d["meas"][m, 2]
        elif q == "viol":
            f = d["freq"][m]
            v = f[:, VIO_IDX].sum(1) / np.maximum(f[:, A_IDX].sum(1), 1e-12)
        out.append((v.mean(), v.std() / np.sqrt(max(len(v), 1)), len(v)))
    return al, np.array(out)


def none_coop(d):
    m = sel(d, delta=0.0)
    return d["meas"][m, 0].mean()


STRUCT = [("base_lattice", "lattice, N = 10 000", "#009E73", "o"),
          ("rr", "random regular, k = 4, N = 10 000", "#56B4E9", "D"),
          ("base_sf", "scale-free, n = 2 500", "#CC79A7", "s"),
          ("sfrew", "scale-free rewired, n = 2 500", "#E69F00", "v"),
          ("sf10k", "scale-free, n = 10 000", "#332288", "^"),
          ("sf_rscale", "scale-free, n = 2 500, $r_g/g=0.6$", "#882255", "<"),
          ("sf10k_rscale", "scale-free, n = 10 000, $r_g/g=0.6$", "#AA4499", ">"),
          ("sf_norm", "scale-free, n = 2 500, payoff per group", "#999933", "P")]


def comparison_figure(sets, fname, title_extra=""):
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
    used = []
    for (de, row) in ((0.3, 0), (1.0, 1)):
        for (om, col) in ((0.0, 0), (1.0, 1)):
            ax = axs[row, col]
            for name, lab, c, mk in sets:
                d = load(name)
                if d is None:
                    continue
                al, v = curve(d, de, om)
                ax.plot(al, v[:, 0], "-", color=c, marker=mk, ms=2.5, mfc="white")
                ax.fill_between(al, v[:, 0] - v[:, 1], v[:, 0] + v[:, 1], color=c, alpha=0.18, lw=0)
                if (name, lab, c, mk) not in used:
                    used.append((name, lab, c, mk))
            ax.set_ylim(-0.07, 1.07); ax.set_xlim(0, 1)
            fs.title(ax, f"({'abcd'[row * 2 + col]}) {'punishment' if om == 0 else 'reward'}, $\\delta$ = {de:g}")
            if row == 1:
                ax.set_xlabel("participation share $\\alpha$")
            if col == 0:
                ax.set_ylabel("level of cooperation")
    fig.tight_layout()
    fs.legend_below(fig, [Line2D([], [], color=c, marker=mk, mfc="white") for _, _, c, mk in used],
                    [lab for _, lab, _, _ in used], ncol=2)
    p = os.path.join(OUT, fname)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
    fs.to_rgb(p)
    plt.close(fig)


def summary_table(names):
    lines.append("level of cooperation (mean over 10 runs; s.e.) without an institution and averaged over alpha for each budget and incentive")
    for name in names:
        d = load(name)
        if d is None:
            continue
        row = [f"{name:14s} none {none_coop(d):.3f}"]
        for de in (0.3, 1.0):
            for om in (0.0, 1.0):
                al, v = curve(d, de, om)
                drop = al[np.argmax(v[:, 0] < 0.5)] if (v[:, 0] < 0.5).any() else np.nan
                row.append(f"{'P' if om == 0 else 'R'}{de:g}: mean {v[:, 0].mean():.3f}, alpha=0 {v[0, 0]:.3f}, first alpha with C<0.5 {drop}")
        lines.append(" | ".join(row))


def check_base():
    d = load("base_lattice")
    if d is not None:
        old = np.load("data/lattice_budget_dense.npz")
        diffs = []
        for i, de in enumerate(old["delta"]):
            for o, om in enumerate(old["omega"]):
                for a, al in enumerate(old["alpha"]):
                    m = sel(d, delta=de, omega=om, alpha=al)
                    if m.any():
                        diffs.append((de, om, al, d["meas"][m, 0].mean(), old["C"][i, o, a].mean()))
        diffs = np.array(diffs)
        big = diffs[np.abs(diffs[:, 3] - diffs[:, 4]) > 0.05]
        lines.append(f"check lattice: {len(diffs)} points vs lattice_budget_dense; mean |dC| {np.abs(diffs[:, 3] - diffs[:, 4]).mean():.3f}; points with |dC|>0.05: {len(big)}")
        for r in big:
            lines.append(f"   delta {r[0]} omega {r[1]} alpha {r[2]}: new {r[3]:.3f} old {r[4]:.3f}")
    d = load("base_sf")
    if d is not None:
        old = np.load("data/sf_split_dense.npz")
        diffs = []
        for de in (0.3, 1.0):
            for om in (0.0, 1.0):
                for al in np.round(np.arange(0, 1.0001, 0.05), 2):
                    m = sel(d, delta=de, omega=om, alpha=al)
                    mo = np.isclose(old["par"][:, 1], de) & np.isclose(old["par"][:, 2], om) & np.isclose(old["par"][:, 3], al)
                    if m.any() and mo.any():
                        diffs.append(abs(d["meas"][m, 0].mean() - old["real"][mo].mean()))
        lines.append(f"check scale-free: {len(diffs)} points vs sf_split_dense (10 vs 20 networks, other seeds); mean |dC| {np.mean(diffs):.3f}, largest {np.max(diffs):.3f}")


def degree_check():
    import sim_graph_ext as x
    for kind, n in (("sf", 2500), ("sf", 10000), ("rr", 10000), ("lattice", 10000)):
        nf, no, deg = x.network(kind, n, 1)
        g = deg + 1
        lines.append(f"{kind} n={n}: mean group size {g.mean():.2f}; fraction of groups of size 3: {(g == 3).mean():.2f}; "
                     f"r/g at r=3 for size 3: {3 / 3:.2f}; mean r/g over groups {np.mean(3 / g):.2f}")


def mutation():
    lines.append("")
    lines.append("POINT 2: mutation rate 1e-3 per update on networks, same rate per update in the well-mixed simulation (Z = 100, beta = 10)")
    summary_table(["base_lattice", "mut_lattice", "base_sf", "mut_sf"])
    w = None
    if os.path.exists("data/ctrl_wm_mut.npz"):
        w = np.load("data/ctrl_wm_mut.npz")
        par, C = w["par"], w["C"]
        lines.append(f"well-mixed with mutation: none {C[0].mean():.3f}")
        for de in (0.3, 1.0):
            for om in (0.0, 1.0):
                m = np.isclose(par[:, 0], de) & np.isclose(par[:, 1], om)
                v = C[m].mean(1)
                al = par[m, 2]
                drop = al[np.argmax(v < 0.5)] if (v < 0.5).any() else np.nan
                lines.append(f"   {'P' if om == 0 else 'R'}{de:g}: alpha=0 {v[0]:.3f}, mean {v.mean():.3f}, first alpha with C<0.5 {drop}")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
    sets = [("base_lattice", "lattice", "#009E73", "-"), ("mut_lattice", "lattice, mutation", "#009E73", "--"),
            ("base_sf", "scale-free", "#CC79A7", "-"), ("mut_sf", "scale-free, mutation", "#CC79A7", "--")]
    for (de, row) in ((0.3, 0), (1.0, 1)):
        for (om, col) in ((0.0, 0), (1.0, 1)):
            ax = axs[row, col]
            for name, lab, c, ls in sets:
                d = load(name)
                if d is None:
                    continue
                al, v = curve(d, de, om)
                ax.plot(al, v[:, 0], ls, color=c)
            if w is not None:
                m = np.isclose(w["par"][:, 0], de) & np.isclose(w["par"][:, 1], om)
                ax.plot(w["par"][m, 2], w["C"][m].mean(1), "--", color="k")
            ax.set_ylim(-0.07, 1.07); ax.set_xlim(0, 1)
            fs.title(ax, f"({'abcd'[row * 2 + col]}) {'punishment' if om == 0 else 'reward'}, $\\delta$ = {de:g}")
            if row == 1:
                ax.set_xlabel("participation share $\\alpha$")
            if col == 0:
                ax.set_ylabel("level of cooperation")
    fig.tight_layout()
    h = [Line2D([], [], color=c, ls=ls) for _, _, c, ls in sets] + [Line2D([], [], color="k", ls="--")]
    fs.legend_below(fig, h, [s[1] for s in sets] + ["well-mixed, mutation"], ncol=3)
    p = os.path.join(OUT, "fig_mutation.png")
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03); fs.to_rgb(p); plt.close(fig)


def boundary():
    d = load("boundary")
    if d is None:
        return
    lines.append("")
    lines.append("POINT 3: lattice near the loss of cooperation, 48 runs of 8000 MCS per value; probability that cooperation is kept [95% Wilson]")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for i, de in enumerate((0.3, 0.6, 1.0)):
        ax = axs[i]
        for om, c in ((0.0, fs.ORANGE), (1.0, fs.BLUE)):
            m = sel(d, delta=de, omega=om)
            al = np.unique(d["par"][m, K["alpha"]])
            ks, ci = [], []
            for a in al:
                mm = m & np.isclose(d["par"][:, K["alpha"]], a)
                k = int((d["meas"][mm, 0] > 0.05).sum()); n = int(mm.sum())
                ks.append(k / n); ci.append(wilson(k, n))
                tl = d["t_lost"][mm]; tl = tl[tl >= 0]
                lines.append(f"   delta {de} {'punishment' if om == 0 else 'reward'} alpha {a:.3f}: kept {k}/{n} = {k / n:.2f} "
                             f"[{ci[-1][0]:.2f}, {ci[-1][1]:.2f}]; median time of loss {np.median(tl) if len(tl) else 'none'}")
            ci = np.array(ci)
            ax.fill_between(al, ci[:, 0], ci[:, 1], color=c, alpha=0.2, lw=0)
            ax.plot(al, ks, "-o", color=c, mfc="white", ms=3)
        ax.set_ylim(-0.07, 1.07)
        fs.title(ax, f"({'abc'[i]}) lattice, $\\delta$ = {de:g}")
        ax.set_xlabel("participation share $\\alpha$")
        if i == 0:
            ax.set_ylabel("probability that\ncooperation is kept")
    fig.tight_layout()
    fs.legend_below(fig, [Line2D([], [], color=fs.ORANGE, marker="o", mfc="white"), Line2D([], [], color=fs.BLUE, marker="o", mfc="white")],
                    ["punishment", "reward"], ncol=2)
    p = os.path.join(OUT, "fig_boundary_probability.png")
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03); fs.to_rgb(p); plt.close(fig)


def repeat():
    d = load("repeat")
    if d is None:
        return
    lines.append("")
    lines.append("POINT 3: scale-free n = 2500, 10 networks x 10 initial conditions, delta = 0.3; share of runs per outcome and share of variance of cooperation between networks")
    for om in (0.0, 1.0):
        for a in (0.0, 0.5, 0.9, 1.0):
            m = sel(d, omega=om, alpha=a)
            c = d["meas"][m, 0]; net = d["par"][m, K["net"]]; cls = d["cls"][m]
            groups = [c[net == u] for u in np.unique(net)]
            between = np.var([g.mean() for g in groups]); total = np.var(c)
            shares = [np.mean(cls == k) for k in range(5)]
            lines.append(f"   {'punishment' if om == 0 else 'reward'} alpha {a}: mean C {c.mean():.3f}; outcomes "
                         + ", ".join(f"{CLASSES[k]} {shares[k]:.2f}" for k in range(5))
                         + f"; between-network share of variance {between / total if total > 0 else np.nan:.2f}")


def promises():
    lines.append("")
    lines.append("POINT 6: players who accept, groups with a formed commitment, cooperation, violators among those who accept; group-weighted acceptance on networks")
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.9), sharex=True, sharey=True)
    for r_, name in enumerate(("base_lattice", "base_sf")):
        d = load(name)
        if d is None:
            continue
        for c_, (de, om) in enumerate(((0.3, 0.0), (0.3, 1.0), (1.0, 0.0), (1.0, 1.0))):
            ax = axs[r_, c_]
            for q, col, ls in (("accept", "#CC79A7", "-"), ("accept_w", "#CC79A7", ":"), ("formed", "#E69F00", "-"),
                               ("coop", "#009E73", "-"), ("viol", "#3b3a37", "-")):
                al, v = curve(d, de, om, q)
                ax.plot(al, v[:, 0], ls, color=col)
            for a in (0.0, 0.5, 0.9, 1.0):
                vals = {q: curve(d, de, om, q)[1][int(round(a / 0.05))][0] for q in ("accept", "accept_w", "formed", "coop", "viol")}
                lines.append(f"   {name} {'P' if om == 0 else 'R'}{de:g} alpha {a}: accept {vals['accept']:.2f}, "
                             f"accept weighted by groups {vals['accept_w']:.2f}, formed {vals['formed']:.2f}, cooperation {vals['coop']:.2f}, violators {vals['viol']:.2f}")
            ax.set_ylim(-0.07, 1.07); ax.set_xlim(0, 1)
            fs.title(ax, f"({'abcdefgh'[r_ * 4 + c_]}) {'P' if om == 0 else 'R'}, $\\delta$ = {de:g}")
            if r_ == 1:
                ax.set_xlabel("$\\alpha$")
            if c_ == 0:
                ax.set_ylabel(("lattice" if r_ == 0 else "scale-free") + "\nfraction")
    fig.tight_layout()
    h = [Line2D([], [], color="#CC79A7"), Line2D([], [], color="#CC79A7", ls=":"), Line2D([], [], color="#E69F00"),
         Line2D([], [], color="#009E73"), Line2D([], [], color="#3b3a37")]
    fs.legend_below(fig, h, ["players who accept", "acceptance weighted by group memberships", "groups with a formed commitment",
                             "level of cooperation", "violators among those who accept"], ncol=2)
    p = os.path.join(OUT, "fig_promises_delivery_new.png")
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03); fs.to_rgb(p); plt.close(fig)


def hubs():
    d = load("hubs")
    if d is None:
        return
    lines.append("")
    lines.append("POINT 8: scale-free n = 2500, delta = 0.3; the 5% best connected players start with one strategy (random = all random)")
    names = {-1: "random", 6: "ACD", 4: "ADD", 0: "NDD"}
    for om in (0.0, 1.0):
        for a in (0.0, 0.5, 0.9):
            row = []
            for h in (-1, 6, 4, 0):
                m = sel(d, omega=om, alpha=a, hubs=h)
                c = d["meas"][m, 0]; cls = d["cls"][m]
                row.append(f"{names[h]} C {c.mean():.2f} (committed coop {np.mean(cls == 0):.1f}, empty {np.mean(cls == 2):.1f}, defection {np.mean(cls == 3):.1f})")
            lines.append(f"   {'punishment' if om == 0 else 'reward'} alpha {a}: " + "; ".join(row))


if __name__ == "__main__":
    check_base()
    degree_check()
    lines.append("")
    lines.append("POINTS 1 AND 8: structures compared")
    summary_table([s[0] for s in STRUCT])
    comparison_figure(STRUCT[:5], "fig_structures.png")
    comparison_figure([STRUCT[0], STRUCT[2], STRUCT[4], STRUCT[5], STRUCT[6], STRUCT[7]], "fig_dilemma_strength.png")
    mutation()
    boundary()
    repeat()
    promises()
    hubs()
    if os.path.exists("results/ctrl_interfaces.txt"):
        lines.append("")
        lines.append("POINT 8: pairwise interfaces on the lattice")
        lines += ["   " + l for l in open("results/ctrl_interfaces.txt").read().strip().split("\n")]
    open(os.path.join(OUT, "ctrl_results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
