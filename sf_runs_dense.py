import sys
import time
from multiprocessing import Pool

import networkx as nx
import numpy as np

import sim_graph_fast as g
from scalefree_degree import realised_per_agent
from scalefree_outcomes import classify

N, M_BA = 2500, 2
R, EPS, K = 3.0, 0.3, 0.1
MCS, WINDOW = 10000, 1000
TF = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
DELTA = (0.3, 0.6, 1.0)
OMEGA = (0.0, 1.0)
ALPHA = tuple(np.round(np.arange(0, 1.0001, 0.025), 3))


def task(args):
    part, tf, de, om, al, sd = args
    G = nx.barabasi_albert_graph(N, M_BA, seed=sd)
    nf, no, deg = g.to_csr([sorted(G.neighbors(v)) for v in range(N)])
    st = np.random.default_rng(sd * 100 + 7).integers(0, 8, size=N).astype(np.int64)
    fr = g.run_g(st, nf, no, deg, R, 0, tf, al, om, de, EPS, K, MCS, MCS - WINDOW, sd, False, 1.0)
    comp = np.bincount(st, minlength=8) / N
    real = float(realised_per_agent(st, nf, no, tf).mean())
    return part, tf, de, om, al, sd, real, fr.mean(0), comp, classify(comp)


def tasks_for(part):
    if part == "none":
        return [("none", tf, 0.0, 1.0, 0.0, sd) for tf in TF for sd in range(1, 21)]
    if part == "split":
        return [("split", 0.8, de, om, al, sd) for de in DELTA for om in OMEGA for al in ALPHA for sd in range(1, 21)]
    return [("tau", tf, 0.3, om, al, sd) for tf in TF for om in OMEGA for al in ALPHA for sd in range(1, 11)]


if __name__ == "__main__":
    parts = sys.argv[1:] or ["none", "split", "tau"]
    for part in parts:
        t0 = time.time()
        jobs = tasks_for(part)
        with Pool(14) as pool:
            res = pool.map(task, jobs, chunksize=2)
        np.savez(f"data/sf_{part}_dense.npz",
                 par=np.array([r[1:6] for r in res], float),
                 real=np.array([r[6] for r in res]),
                 freq=np.array([r[7] for r in res]),
                 comp=np.array([r[8] for r in res]),
                 cls=np.array([r[9] for r in res]))
        print(f"{part}: {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
