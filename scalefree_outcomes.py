import numpy as np, time
import networkx as nx
from multiprocessing import Pool
import sim_graph_fast as g
from scalefree_degree import realised_per_agent

N, M_BA = 2500, 2
R, EPS, K, DELTA, OMEGA, TFRAC = 3.0, 0.3, 0.1, 0.3, 1.0, 0.8
MCS = 10000
SEEDS = list(range(1, 41))
ALPHAS = [0.0, 0.3, 0.6, 0.75, 0.9, 1.0]
CLASSES = ["committed coop", "uncommitted coop", "empty commitment", "defection", "mixed"]


def classify(comp):
    groups = [comp[6] + comp[7], comp[1] + comp[3], comp[4] + comp[5], comp[0] + comp[2]]
    k = int(np.argmax(groups))
    return k if groups[k] > 0.5 else 4


def task(args):
    rule, al, sd = args
    G = nx.barabasi_albert_graph(N, M_BA, seed=sd)
    nf, no, deg = g.to_csr([sorted(G.neighbors(v)) for v in range(N)])
    st = np.random.default_rng(sd * 100 + 7).integers(0, 8, size=N).astype(np.int64)
    g.run_g(st, nf, no, deg, R, 0, TFRAC, al, OMEGA, DELTA, EPS, K, MCS, MCS - 1, sd,
            rule == "santos", R + 5 * DELTA + 1.0)
    comp = np.bincount(st, minlength=8) / N
    return rule, al, sd, float(realised_per_agent(st, nf, no, TFRAC).mean()), \
        float(comp[[2, 3, 6, 7]].sum()), classify(comp)


if __name__ == "__main__":
    t0 = time.time()
    tasks = [(rule, al, sd) for rule in ("fermi", "santos") for al in ALPHAS for sd in SEEDS]
    with Pool(14) as pool:
        res = pool.map(task, tasks)
    out, lines = {}, []
    hdr = f"{'rule':6s} {'alpha':>5s}  realised(mean, median)  j=C   " + "  ".join(CLASSES)
    print(hdr); lines.append(hdr)
    for rule in ("fermi", "santos"):
        for al in ALPHAS:
            rows = [r for r in res if r[0] == rule and r[1] == al]
            real = np.array([r[3] for r in rows]); jc = np.array([r[4] for r in rows])
            cls = np.bincount([r[5] for r in rows], minlength=5) / len(rows)
            key = f"{rule}_a{al}"
            out[key + "_real"] = real; out[key + "_jC"] = jc; out[key + "_class"] = cls
            s = (f"{rule:6s} {al:5.2f}  {real.mean():.2f} ({np.median(real):.2f})            "
                 f"{jc.mean():.2f}  " + "  ".join(f"{c:>{len(n)}.2f}" for c, n in zip(cls, CLASSES)))
            print(s, flush=True); lines.append(s)
    np.savez("data/scalefree_outcomes.npz", alphas=np.array(ALPHAS), **out)
    with open("results/scalefree_outcomes.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("SCALEFREE_OUTCOMES DONE", round(time.time() - t0), "s")
