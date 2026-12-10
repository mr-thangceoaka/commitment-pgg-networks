import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs
from figstyle import plt

fs.setup(box=True)
S = np.load("data/wm_sim.npz")
W = np.load("data/wellmixed_split.npz")
T = np.load("data/wm_tau.npz")
C, par = S["C"], S["par"]
nh, nt, nb = int(S["nheat"]), int(S["ntau"]), int(S["nbudget"])
OUT = "figures/wellmixed_sim_vs_markov.png"


def find(tau=4, delta=0.0, eps=0.3, omega=1.0, alpha=0.0):
    m = np.all(np.isclose(par, [tau, delta, eps, omega, alpha]), axis=1)
    i = np.where(m)[0]
    return C[i[0]]


fig = plt.figure(figsize=(fs.WIDE_W, 7.4))
gs = fig.add_gridspec(3, 3, hspace=0.7, wspace=0.42)
grid = np.round(np.arange(0, 1.0001, 0.2), 1)
ja = [int(np.argmin(np.abs(W["alpha"] - a))) for a in grid]
H_mk = W["map_b10"][:, ja]
H_sim = np.array([[find(delta=0.3, omega=o, alpha=a).mean() for a in grid] for o in grid])
for k, (M, ttl) in enumerate(((H_mk, "(a) Markov chain, rare mutations"), (H_sim, "(b) simulation, no mutation"))):
    ax = fig.add_subplot(gs[0, k])
    im = ax.imshow(M, origin="lower", cmap=fs.SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.3, color=fs.text_on(M[i, j]))
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{a:g}" for a in grid])
    ax.set_yticks(range(6)); ax.set_yticklabels([f"{a:g}" for a in grid])
    ax.set_xlabel(r"participation share $\alpha$")
    ax.tick_params(length=0)
    if k == 0:
        ax.set_ylabel(r"reward share $\omega$")
    fs.title(ax, ttl)
ax = fig.add_subplot(gs[0, 2])
D = H_sim - H_mk
im2 = ax.imshow(D, origin="lower", cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{D[i, j]:+.2f}", ha="center", va="center", fontsize=6.0)
ax.set_xticks(range(6)); ax.set_xticklabels([f"{a:g}" for a in grid])
ax.set_yticks(range(6)); ax.set_yticklabels([f"{a:g}" for a in grid])
ax.set_xlabel(r"participation share $\alpha$")
ax.tick_params(length=0)
fs.title(ax, "(c) simulation minus Markov")

tf = np.arange(6) / 5
ttls = ("(d) no institution", r"(e) punishment, $\alpha=0$", r"(f) reward, $\alpha=0$")
for k in range(3):
    ax = fig.add_subplot(gs[1, k])
    if k == 0:
        mk = T["none"][:, 8]
        sim = np.array([find(tau=t, delta=0.0) for t in range(6)])
    else:
        o = k - 1
        mk = T["split"][:, o, 0, 8]
        sim = np.array([find(tau=t, delta=0.3, omega=float(o), alpha=0.0) for t in range(6)])
    m, se = sim.mean(1), sim.std(1, ddof=1) / np.sqrt(sim.shape[1])
    ax.plot(tf, mk, color=fs.INK2, ls="--", marker="^", ms=3.5, lw=1.1)
    ax.fill_between(tf, m - se, m + se, color=fs.BLUE, alpha=0.2, lw=0)
    ax.plot(tf, m, color=fs.BLUE, marker="o", ms=3.5, lw=1.2)
    ax.set_xticks(tf); ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"commitment threshold $\tau/G$")
    if k == 0:
        ax.set_ylabel("cooperation")
    fs.title(ax, ttls[k])

al = np.round(np.arange(0, 1.0001, 0.05), 2)
e = int(np.argmin(np.abs(W["eps2"] - 0.3)))
cols = (fs.ORD5[0], fs.ORD5[2], fs.ORD5[4])
for o, ttl in ((0, "(g) punishment"), (1, "(h) reward")):
    ax = fig.add_subplot(gs[2, o])
    for k, de in enumerate((0.3, 0.6, 1.0)):
        ax.plot(W["alpha"], W["han_b10"][e, k, o], color=cols[k], ls="--", lw=1.1)
        sim = np.array([find(delta=de, eps=0.3, omega=float(o), alpha=float(a)) for a in al])
        ax.plot(al, sim.mean(1), color=cols[k], lw=1.3, marker="o", ms=2.6)
    ax.set_ylim(-0.04, 1.06); ax.set_xlabel(r"participation share $\alpha$")
    if o == 0:
        ax.set_ylabel("cooperation")
    fs.title(ax, ttl)
ax = fig.add_subplot(gs[2, 2])
ax.axis("off")
h = [Line2D([], [], color=fs.INK2, ls="--", marker="^", ms=3.5, label="Markov chain (current paper)"),
     Line2D([], [], color=fs.BLUE, marker="o", ms=3.5, label="simulation, no mutation (20 runs)")]
h += [Line2D([], [], color=c, lw=1.3, label=f"per-capita budget $\\delta={d:g}$") for c, d in zip(cols, (0.3, 0.6, 1.0))]
ax.legend(handles=h, loc="center left", frameon=False, fontsize=7.2, title="lines: dashed = Markov, solid = simulation",
          title_fontsize=7.2)
fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.04)
fs.to_rgb(OUT)

print("heatmap: mean |sim - Markov| = %.3f, max = %.3f" % (np.abs(D).mean(), np.abs(D).max()))
for o, name in ((1, "reward"), (0, "punishment")):
    print(name, "omega row, sim:", np.round(H_sim[int(o * 5)], 2), "| Markov:", np.round(H_mk[int(o * 5)], 2))
print("threshold none sim:", np.round([find(tau=t, delta=0.0).mean() for t in range(6)], 2), "Markov:", np.round(T["none"][:, 8], 2))
for o, name in ((0, "punish"), (1, "reward")):
    print("threshold", name, "sim:", np.round([find(tau=t, delta=0.3, omega=float(o)).mean() for t in range(6)], 2),
          "Markov:", np.round(T["split"][:, o, 0, 8], 2))
for o, name in ((0, "punish"), (1, "reward")):
    for k, de in enumerate((0.3, 0.6, 1.0)):
        sim = np.array([find(delta=de, eps=0.3, omega=float(o), alpha=float(a)).mean() for a in al])
        print(f"budget {name} delta={de}: sim max {sim.max():.2f} at alpha={al[sim.argmax()]:.2f}, alpha=0 {sim[0]:.2f} | "
              f"Markov alpha=0 {W['han_b10'][e, k, o][0]:.2f}, max {W['han_b10'][e, k, o].max():.2f}")
spread = np.array([find(delta=0.3, omega=0.0, alpha=0.0), find(delta=0.3, omega=1.0, alpha=0.0)])
print("run-to-run spread at alpha=0 (punish, reward):", np.round(spread.std(1), 2))
