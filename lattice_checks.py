import numpy as np, time
from multiprocessing import Pool
from numba import njit
import sim_lattice_fast as f

L = 100
R, TAU, EPS, K = 3.0, 4, 0.3, 0.1
META_ALPHAS = [0.75, 0.7625, 0.775, 0.78, 0.7875, 0.80, 0.8125, 0.82]
META_SEEDS = list(range(1, 49))
META_MCS = 40000
DS = 20
LONG_MCS = 100000
LONG_CASES = [("baseline", 0.0, 0.0), ("compliance", 0.0, 0.3), ("alpha0.75", 0.75, 0.3)]
LONG_SEEDS = [1, 2, 3, 4]
REAL_CASES = [("baseline", 0.0, 0.0), ("alpha0", 0.0, 0.3), ("alpha0.4", 0.4, 0.3),
              ("alpha0.75", 0.75, 0.3)]
REAL_SEEDS = [1, 2, 3, 4]


@njit(cache=True)
def realised_coop(strat, nbr, tau):
    N = strat.shape[0]
    tot = 0.0
    for c in range(N):
        nA = strat[c] // 4
        for m in range(4):
            nA += strat[nbr[c, m]] // 4
        formed = nA >= tau
        for m in range(5):
            s = strat[c] if m == 0 else strat[nbr[c, m - 1]]
            tot += ((s // 2) % 2) if formed else (s % 2)
    return tot / (5.0 * N)


def init(seed):
    rng = np.random.default_rng(seed * 100 + 7)
    return rng.integers(0, 8, size=L * L).astype(np.int64)


def amp_of(fr):
    return float(np.sqrt(fr.var(0).max()))


def task(args):
    kind = args[0]
    nbr = f.vonneumann_neighbors(L)
    if kind == "meta":
        _, al, sd = args
        st = init(sd)
        fr = f.run_fast(st, nbr, R, TAU, al, 1.0, 0.3, EPS, K, META_MCS, 0, sd)
        coop = f.coop_series(fr)
        nK = fr[:, [1, 3, 5, 7]].sum(1)
        nJ = fr[:, [2, 3, 6, 7]].sum(1)
        nA = fr[:, 4:].sum(1)
        zero = np.nonzero((nK <= 0.0) & ((nJ <= 0.0) | (nA <= 0.0)))[0]
        t_ext = int(zero[0]) if zero.size else -1
        win = fr[5000:8000]
        late = fr[META_MCS - 3000:]
        return dict(kind=kind, alpha=al, seed=sd, t_ext=t_ext,
                    C_win=float(coop[5000:8000].mean()), A_win=amp_of(win),
                    C_late=float(coop[-3000:].mean()), A_late=amp_of(late),
                    series=coop[::DS].astype(np.float32))
    if kind == "long":
        _, name, al, de, sd = args
        st = init(sd)
        fr = f.run_fast(st, nbr, R, TAU, al, 1.0, de, EPS, K, LONG_MCS, 0, sd)
        coop = f.coop_series(fr)
        return dict(kind=kind, name=name, seed=sd,
                    C_early=float(coop[5000:8000].mean()), A_early=amp_of(fr[5000:8000]),
                    C_late=float(coop[-3000:].mean()), A_late=amp_of(fr[-3000:]))
    if kind == "real":
        _, name, al, de, sd = args
        st = init(sd)
        f.run_fast(st, nbr, R, TAU, al, 1.0, de, EPS, K, 5000, 4999, sd)
        jfrac, real = [], []
        for ch in range(6):
            f.run_fast(st, nbr, R, TAU, al, 1.0, de, EPS, K, 500, 499, sd * 1000 + ch)
            jfrac.append(float(((st // 2) % 2).mean()))
            real.append(realised_coop(st, nbr, TAU))
        return dict(kind=kind, name=name, seed=sd,
                    jfrac=float(np.mean(jfrac)), real=float(np.mean(real)))
    raise ValueError(kind)


if __name__ == "__main__":
    t0 = time.time()
    tasks = [("long", n, a, d, s) for n, a, d in LONG_CASES for s in LONG_SEEDS]
    tasks += [("meta", a, s) for a in META_ALPHAS for s in META_SEEDS]
    tasks += [("real", n, a, d, s) for n, a, d in REAL_CASES for s in REAL_SEEDS]
    f.run_fast(init(1), f.vonneumann_neighbors(L), R, TAU, 0.0, 1.0, 0.0, EPS, K, 2, 0, 1)
    realised_coop(init(1), f.vonneumann_neighbors(L), TAU)
    res = []
    with Pool(14) as pool:
        for k, r in enumerate(pool.imap_unordered(task, tasks)):
            res.append(r)
            if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                print(f"  {k+1}/{len(tasks)} done [{time.time()-t0:.0f}s]", flush=True)

    out = {}
    meta = [r for r in res if r["kind"] == "meta"]
    for al in META_ALPHAS:
        rows = sorted([r for r in meta if r["alpha"] == al], key=lambda r: r["seed"])
        key = f"{al:.4f}"
        out[f"meta_text_{key}"] = np.array([r["t_ext"] for r in rows])
        out[f"meta_Cwin_{key}"] = np.array([r["C_win"] for r in rows])
        out[f"meta_Awin_{key}"] = np.array([r["A_win"] for r in rows])
        out[f"meta_Clate_{key}"] = np.array([r["C_late"] for r in rows])
        out[f"meta_Alate_{key}"] = np.array([r["A_late"] for r in rows])
        out[f"meta_series_{key}"] = np.stack([r["series"] for r in rows])
        t = out[f"meta_text_{key}"]
        print(f"alpha={al:.4f}: extinct by 8e3={np.mean((t >= 0) & (t < 8000)):.2f} "
              f"by 4e4={np.mean(t >= 0):.2f}  A_win={out[f'meta_Awin_{key}'].mean():.4f}",
              flush=True)
    for n, _, _ in LONG_CASES:
        rows = sorted([r for r in res if r["kind"] == "long" and r["name"] == n],
                      key=lambda r: r["seed"])
        for q in ("C_early", "A_early", "C_late", "A_late"):
            out[f"long_{n}_{q}"] = np.array([r[q] for r in rows])
        print(f"long {n}: coop {out[f'long_{n}_C_early'].mean():.3f}->"
              f"{out[f'long_{n}_C_late'].mean():.3f}  amp {out[f'long_{n}_A_early'].mean():.4f}->"
              f"{out[f'long_{n}_A_late'].mean():.4f}", flush=True)
    for n, _, _ in REAL_CASES:
        rows = sorted([r for r in res if r["kind"] == "real" and r["name"] == n],
                      key=lambda r: r["seed"])
        out[f"real_{n}_jfrac"] = np.array([r["jfrac"] for r in rows])
        out[f"real_{n}_real"] = np.array([r["real"] for r in rows])
        print(f"real {n}: j-fraction {out[f'real_{n}_jfrac'].mean():.3f}  "
              f"realised {out[f'real_{n}_real'].mean():.3f}", flush=True)
    out["meta_alphas"] = np.array(META_ALPHAS)
    out["meta_ds"] = DS
    np.savez("data/lattice_checks.npz", **out)
    print("LATTICE_CHECKS DONE", round(time.time() - t0), "s", flush=True)
