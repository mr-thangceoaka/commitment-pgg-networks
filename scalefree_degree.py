import numpy as np, time
import networkx as nx
from multiprocessing import Pool
from numba import njit
import sim_graph_fast as g

N, M_BA = 2500, 2
R, EPS, K, DELTA, OMEGA = 3.0, 0.3, 0.1, 0.3, 1.0
MCS, REC = 6000, 4000
SEEDS = list(range(1, 7))
ALPHAS = [0.0, 0.6, 0.9]
CLASSES = [(2, 2), (3, 3), (4, 5), (6, 10), (11, 30), (31, 10 ** 6)]


@njit(cache=True)
def realised_per_agent(strat, nf, no, tfrac):
    n = strat.shape[0]
    num = np.zeros(n); den = np.zeros(n)
    for c in range(n):
        dc = no[c + 1] - no[c]; Ng = dc + 1
        nA = strat[c] // 4
        for m in range(dc):
            nA += strat[nf[no[c] + m]] // 4
        formed = nA >= int(np.ceil(tfrac * Ng))
        for mm in range(Ng):
            a = c if mm == 0 else nf[no[c] + mm - 1]
            s = strat[a]
            num[a] += ((s // 2) % 2) if formed else (s % 2)
            den[a] += 1.0
    return num / den


def task(args):
    rule, al, tfrac, sd = args
    G = nx.barabasi_albert_graph(N, M_BA, seed=sd)
    adj = [sorted(G.neighbors(v)) for v in range(N)]
    nf, no, deg = g.to_csr(adj)
    st = np.random.default_rng(sd * 100 + 7).integers(0, 8, size=N).astype(np.int64)
    santos = rule == "santos"
    fr = g.run_g(st, nf, no, deg, R, 0, tfrac, al, OMEGA, DELTA, EPS, K, MCS, REC, sd,
                 santos, R + 5 * DELTA + 1.0)
    coop = float(fr[:, g.JBIT == 1].sum(1).mean())
    real = realised_per_agent(st, nf, no, tfrac)
    jC = ((st // 2) % 2).astype(float)
    cc = ((st == 6) | (st == 7)).astype(float)
    by = []
    for lo, hi in CLASSES:
        m = (deg >= lo) & (deg <= hi)
        by.append((m.sum(), jC[m].mean() if m.any() else np.nan,
                   cc[m].mean() if m.any() else np.nan, real[m].mean() if m.any() else np.nan))
    return dict(rule=rule, alpha=al, tfrac=tfrac, seed=sd, coop=coop,
                real=float(real.mean()), by=np.array(by))


if __name__ == "__main__":
    t0 = time.time()
    tasks = [(rule, al, 0.8, sd) for rule in ("fermi", "santos") for al in ALPHAS for sd in SEEDS]
    tasks += [("fermi", al, 0.6, sd) for al in ALPHAS for sd in SEEDS[:3]]
    with Pool(14) as pool:
        res = pool.map(task, tasks)
    out = {}
    for rule, tf in (("fermi", 0.8), ("santos", 0.8), ("fermi", 0.6)):
        for al in ALPHAS:
            rows = [r for r in res if r["rule"] == rule and r["alpha"] == al and r["tfrac"] == tf]
            if not rows:
                continue
            c = np.array([r["coop"] for r in rows]); re_ = np.array([r["real"] for r in rows])
            by = np.nanmean(np.stack([r["by"] for r in rows]), 0)
            key = f"{rule}_tf{tf}_a{al}"
            out[key + "_coop"] = c; out[key + "_real"] = re_; out[key + "_by"] = by
            print(f"{rule:6s} tau_frac={tf} alpha={al}: coop {c.mean():.3f}+/-{c.std(ddof=1):.3f}  "
                  f"realised {re_.mean():.3f}", flush=True)
            if tf == 0.8:
                for (lo, hi), row in zip(CLASSES, by):
                    print(f"     deg {lo}-{hi if hi < 10**6 else 'max'} (n~{row[0]:.0f}): j=C {row[1]:.2f}  "
                          f"ACC+ACD {row[2]:.2f}  realised {row[3]:.2f}", flush=True)
    np.savez("data/scalefree_degree.npz", **out)
    print("SCALEFREE_DEGREE DONE", round(time.time() - t0), "s")
