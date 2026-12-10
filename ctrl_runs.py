import sys
import time
from multiprocessing import Pool

import numpy as np

import sim_graph_ext as x
from scalefree_outcomes import classify

R, EPS, K, TFRAC = 3.0, 0.3, 0.1, 0.8
ALPHA = tuple(np.round(np.arange(0, 1.0001, 0.05), 2))
SEEDS = tuple(range(1, 11))
KEYS = ("kind", "n", "rscale", "norm", "mu", "delta", "omega", "alpha", "net", "init", "hubs", "sweeps")


def grid(kind, n, rscale=0.0, norm=0, mu=0.0, deltas=(0.3, 1.0)):
    jobs = [dict(kind=kind, n=n, rscale=rscale, norm=norm, mu=mu, delta=0.0, omega=1.0, alpha=0.0, net=s, init=s)
            for s in SEEDS]
    jobs += [dict(kind=kind, n=n, rscale=rscale, norm=norm, mu=mu, delta=de, omega=om, alpha=al, net=s, init=s)
             for de in deltas for om in (0.0, 1.0) for al in ALPHA for s in SEEDS]
    return jobs


def boundary_jobs():
    d = np.load("data/lattice_budget_dense.npz")
    la, lost = d["alpha"], d["lost"]
    jobs = []
    for i, de in enumerate(d["delta"]):
        for o, om in enumerate(d["omega"]):
            p = lost[i, o].mean(1)
            idx = np.where((p > 0) & (p < 1))[0]
            if len(idx) == 0:
                idx = np.array([int(np.argmax(p >= 1))])
            sel = sorted(set(int(k) for j in idx for k in (j - 1, j, j + 1) if 0 <= k < len(la)))
            jobs += [dict(kind="lattice", n=10000, delta=float(de), omega=float(om), alpha=float(la[k]), net=s,
                          init=s, sweeps=8000) for k in sel for s in range(1, 49)]
    return jobs


def repeat_jobs():
    return [dict(kind="sf", n=2500, delta=0.3, omega=om, alpha=al, net=ns, init=ins)
            for om in (0.0, 1.0) for al in (0.0, 0.5, 0.9, 1.0) for ns in SEEDS for ins in SEEDS]


def hub_jobs():
    return [dict(kind="sf", n=2500, delta=0.3, omega=om, alpha=al, net=s, init=s, hubs=h)
            for om in (0.0, 1.0) for al in (0.0, 0.5, 0.9) for h in (-1, 6, 4, 0) for s in SEEDS]


EXPS = {
    "base_lattice": lambda: grid("lattice", 10000),
    "base_sf": lambda: grid("sf", 2500),
    "sf10k": lambda: grid("sf", 10000),
    "sf10k_rscale": lambda: grid("sf", 10000, rscale=R / 5),
    "sf_rscale": lambda: grid("sf", 2500, rscale=R / 5),
    "sf_norm": lambda: grid("sf", 2500, norm=1),
    "mut_lattice": lambda: grid("lattice", 10000, mu=1e-3),
    "mut_sf": lambda: grid("sf", 2500, mu=1e-3),
    "rr": lambda: grid("rr", 10000),
    "sfrew": lambda: grid("sfrew", 2500),
    "boundary": boundary_jobs,
    "repeat": repeat_jobs,
    "hubs": hub_jobs,
}


def task(job):
    j = dict(rscale=0.0, norm=0, mu=0.0, hubs=-1, sweeps=10000)
    j.update(job)
    nf, no, deg = x.network(j["kind"], j["n"], j["net"])
    n = len(deg)
    st = np.random.default_rng(j["init"] * 100 + 7).integers(0, 8, size=n).astype(np.int64)
    if j["hubs"] >= 0:
        top = np.argsort(-deg)[: n // 20]
        st[top] = j["hubs"]
    sw = j["sweeps"]
    rec = sw - 2000 if sw >= 10000 else sw - 3000
    fr, me, tl = x.run(st, nf, no, deg, R, j["rscale"], 4, TFRAC, j["alpha"], j["omega"], j["delta"], EPS, K,
                       j["mu"], j["norm"], sw, rec, 10, j["init"] * 7919 + j["net"])
    comp = np.bincount(st, minlength=8) / n
    return [j[k] if k in j else np.nan for k in KEYS], fr.mean(0), me.mean(0), comp, classify(comp), tl, \
        fr[:, [4, 5, 6, 7]].sum(1).std(), fr.std(0).max()


def save(name, res, secs):
    par = np.array([[float(v) if not isinstance(v, str) else 0.0 for v in r[0]] for r in res])
    np.savez(f"data/ctrl_{name}.npz", keys=np.array(KEYS), kind=np.array([r[0][0] for r in res]), par=par,
             freq=np.array([r[1] for r in res]), meas=np.array([r[2] for r in res]),
             comp=np.array([r[3] for r in res]), cls=np.array([r[4] for r in res]),
             t_lost=np.array([r[5] for r in res]), amp=np.array([r[7] for r in res]), secs=secs)


if __name__ == "__main__":
    names = sys.argv[1:]
    if names and names[0] == "test":
        for job in (dict(kind="lattice", n=10000, delta=0.3, omega=1.0, alpha=0.0, net=1, init=1, sweeps=300),
                    dict(kind="sf", n=10000, delta=0.3, omega=1.0, alpha=0.0, net=1, init=1, sweeps=300)):
            t0 = time.time(); r = task(job); print(job["kind"], "300 MCS", round(time.time() - t0, 1), "s", r[2])
        sys.exit()
    for name in names:
        t0 = time.time()
        jobs = EXPS[name]()
        with Pool(14) as pool:
            res = pool.map(task, jobs, chunksize=1)
        save(name, res, time.time() - t0)
        print(f"{name}: {len(jobs)} runs in {time.time() - t0:.0f} s", flush=True)
