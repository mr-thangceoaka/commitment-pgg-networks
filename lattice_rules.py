import numpy as np
from multiprocessing import Pool
import sim_graph_fast as g
import sim_lattice_fast as f
from scalefree_degree import realised_per_agent

L = 100
ALPHAS = [0.0, 0.6, 0.9, 1.0]
SEEDS = list(range(1, 7))


def task(args):
    rule, al, sd = args
    nbr = f.vonneumann_neighbors(L)
    nf, no, deg = g.to_csr([list(r) for r in nbr])
    st = np.random.default_rng(sd * 100 + 7).integers(0, 8, size=L * L).astype(np.int64)
    fr = g.run_g(st, nf, no, deg, 3.0, 0, 0.8, al, 1.0, 0.3, 0.3, 0.1, 8000, 5000, sd,
                 rule == "santos", 3.0 + 5 * 0.3 + 1.0)
    return rule, al, sd, float(fr[:, g.JBIT == 1].sum(1).mean()), \
        float(realised_per_agent(st, nf, no, 0.8).mean())


if __name__ == "__main__":
    tasks = [(rule, al, sd) for rule in ("fermi", "santos") for al in ALPHAS for sd in SEEDS]
    with Pool(14) as pool:
        res = pool.map(task, tasks)
    lines = []
    for rule in ("fermi", "santos"):
        for al in ALPHAS:
            rows = [r for r in res if r[0] == rule and r[1] == al]
            jc = np.array([r[3] for r in rows]); re_ = np.array([r[4] for r in rows])
            s = (f"lattice {rule:6s} alpha={al:.1f}: j=C {jc.mean():.3f}+/-{jc.std(ddof=1):.3f}  "
                 f"realised {re_.mean():.3f}+/-{re_.std(ddof=1):.3f}")
            print(s, flush=True); lines.append(s)
    with open("results/lattice_rules.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
