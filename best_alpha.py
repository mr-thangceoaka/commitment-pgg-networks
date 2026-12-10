import numpy as np
import ctrl_analyze as pa
import make_figures as mf

L = np.load("data/lattice_budget_dense.npz")
S = np.load("data/sf_split_dense.npz")
rows = []
for k, de in enumerate(L["delta"]):
    for o, om in enumerate(L["omega"]):
        C = L["C"][k, o]
        m = C.mean(1)
        b = int(np.argmax(m))
        near = L["alpha"][m >= m[b] - 0.02]
        kept = int((C[b] > 0.05).sum())
        rows.append(("lattice", de, om, L["alpha"][b], m[b], near.min(), near.max(), kept, C.shape[1]))
    for om in (0.0, 1.0):
        al = np.unique(np.round(S["par"][:, 3], 4))
        vals = []
        for a in al:
            msk = np.isclose(S["par"][:, 1], de) & np.isclose(S["par"][:, 2], om) & np.isclose(S["par"][:, 3], a)
            vals.append(S["real"][msk])
        m = np.array([v.mean() for v in vals])
        b = int(np.argmax(m))
        near = al[m >= m[b] - 0.02]
        rows.append(("scale-free", de, om, al[b], m[b], near.min(), near.max(), int((vals[b] > 0.05).sum()), len(vals[b])))
for r in rows:
    lo, hi = pa.wilson(r[7], r[8])
    print(f"{r[0]:10s} delta {r[1]:.1f} {'P' if r[2] == 0 else 'R'} best {r[3]:.3f} C {r[4]:.3f} within0.02 {r[5]:.3f}-{r[6]:.3f} kept {r[7]}/{r[8]} [{lo:.2f},{hi:.2f}]")
al = np.unique(mf.PAR[mf.sel(2), mf.COL["a"]]); om = np.unique(mf.PAR[mf.sel(2), mf.COL["om"]])
G = np.array([[mf.D["pt_C"][mf.sel(2, a=a, om=o)].mean() for a in al] for o in om])
i, j = np.unravel_index(np.argmax(G), G.shape)
print("mixed lattice delta 0.3: best omega", om[i], "alpha", al[j], "C", round(G[i, j], 3), "pure reward alpha 0", round(G[-1, 0], 3))
print("cells within 0.02:", [(om[a], al[b]) for a, b in zip(*np.where(G >= G[i, j] - 0.02))])
