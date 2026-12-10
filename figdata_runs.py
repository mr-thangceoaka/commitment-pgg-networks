import numpy as np, time
from multiprocessing import Pool
import sim_lattice_rc as rc
import sim_lattice_fast as f

L = 100
R0, TAU0, EPS0, K = 3.0, 4, 0.3, 0.1


def corr(a, b):
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pt(args):
    g, al, om, de, ep, r, tau, sd, mcs, rec = args
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, sd)
    fr, re = rc.run_rc(st, nbr, r, tau, al, om, de, ep, K, mcs, rec, sd)
    cm = np.full((8, 8), np.nan)
    for a in range(8):
        for b in range(a + 1, 8):
            cm[a, b] = cm[b, a] = corr(fr[:, a], fr[:, b])
    return ("pt", [g, al, om, de, ep, r, tau, sd], float(re.mean()),
            float(fr[:, [2, 3, 6, 7]].sum(1).mean()), rc.amplitude(fr), fr.mean(0), cm)


def long_run(args):
    name, al, de, sd = args
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, sd)
    fr, re = rc.run_rc(st, nbr, R0, TAU0, al, 1.0, de, EPS0, K, 100000, 5000, sd)
    e, l = slice(0, 3000), slice(-3000, None)
    return ("long", name, sd, float(re[e].mean()), float(re[l].mean()),
            rc.amplitude(fr[e]), rc.amplitude(fr[l]))


def ic_run(args):
    name, al, om, de, frac, sd = args
    nbr = f.vonneumann_neighbors(L)
    rng = np.random.default_rng(sd * 1000 + int(frac * 100))
    commit = rng.random(L * L) < frac
    st = (4 * commit + rng.integers(0, 4, size=L * L)).astype(np.int64)
    fr, re = rc.run_rc(st, nbr, R0, TAU0, al, om, de, EPS0, K, 8000, 5000, sd)
    return ("ic", name, frac, sd, float(re.mean()))


def series_run(_):
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, 1)
    fr, re = rc.run_rc(st, nbr, R0, TAU0, 0.0, 1.0, 0.0, EPS0, K, 4000, 0, 1)
    return ("ts", fr, re)


def snap_run(_):
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, 1)
    f.run_fast(st, nbr, R0, TAU0, 0.0, 1.0, 0.0, EPS0, K, 3000, 2999, 1)
    snaps = [st.copy()]
    for k in range(12):
        f.run_fast(st, nbr, R0, TAU0, 0.0, 1.0, 0.0, EPS0, K, 25, 24, 1000 + k)
        snaps.append(st.copy())
    return ("snap", np.array(snaps, np.int8))


def amc6_run(_):
    from repro_figs import run_from_config
    nbr = f.vonneumann_neighbors(L)
    strat = np.empty(L * L, np.int64)
    for x in range(L):
        band = 6 if x < L // 3 else (4 if x < 2 * L // 3 else 0)
        strat[x * L:(x + 1) * L] = band
    snaps = np.array([1, 20, 50, 500], np.int64)
    cfg = run_from_config(strat, nbr, 2.5, 4, 0.0, 0.0, 0.06, 0.0, K, snaps, 7)
    return ("amc6", snaps, cfg)


def run(task):
    kind = task[0]
    return {"pt": pt, "long": long_run, "ic": ic_run, "ts": series_run,
            "snap": snap_run, "amc6": amc6_run}[kind](task[1])


def build_tasks():
    T = []
    for sd in range(1, 21):
        T.append(("pt", (0, 0.0, 1.0, 0.0, EPS0, R0, TAU0, sd, 8000, 5000)))
        T.append(("pt", (0, 0.0, 1.0, 0.3, EPS0, R0, TAU0, sd, 8000, 5000)))
        T.append(("pt", (0, 0.75, 1.0, 0.3, EPS0, R0, TAU0, sd, 8000, 5000)))
    fine = [0.75, 0.7625, 0.775, 0.78, 0.7875, 0.80, 0.8125, 0.82]
    for a in [0.1, 0.2, 0.3, 0.4, 0.55, 0.6, 0.65, 0.7, 0.725, 0.85, 0.9, 1.0] + fine:
        for sd in range(1, (49 if a in fine else 13)):
            T.append(("pt", (1, a, 1.0, 0.3, EPS0, R0, TAU0, sd, 8000, 5000)))
    for a in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        for om in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            for sd in range(1, 9):
                T.append(("pt", (2, a, om, 0.3, EPS0, R0, TAU0, sd, 15000, 12000)))
    for ep in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for sd in range(1, 7):
            T.append(("pt", (3, 0.0, 1.0, 0.0, ep, R0, TAU0, sd, 8000, 5000)))
            T.append(("pt", (3, 0.0, 1.0, 0.3, ep, R0, TAU0, sd, 8000, 5000)))
    for tau in range(6):
        for r in [3.0, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 4.0, 4.2, 4.4, 4.6, 4.8, 5.0]:
            for sd in range(1, 7):
                T.append(("pt", (4, 0.0, 1.0, 0.0, 0.0, r, tau, sd, 8000, 5000)))
    for om in [0.0, 1.0]:
        for de in np.round(np.arange(0.02, 0.181, 0.02), 2):
            for r in np.round(np.arange(1.0, 5.001, 0.25), 2):
                for sd in range(1, 5):
                    T.append(("pt", (5, 0.0, om, float(de), 0.0, float(r), 4, sd, 8000, 5000)))
    for name, a, de in [("baseline", 0.0, 0.0), ("compliance", 0.0, 0.3), ("alpha0.75", 0.75, 0.3)]:
        for sd in range(1, 5):
            T.append(("long", (name, a, de, sd)))
    for name, a, om, de in [("baseline", 0.0, 1.0, 0.0), ("punishment", 0.0, 0.0, 0.3),
                            ("reward", 0.0, 1.0, 0.3)]:
        for frac in [0.1, 0.5, 0.9]:
            for sd in range(1, 5):
                T.append(("ic", (name, a, om, de, frac, sd)))
    T += [("ts", None), ("snap", None), ("amc6", None)]
    T.sort(key=lambda t: 0 if t[0] == "long" else (1 if t[0] == "pt" and t[1][8] > 8000 else 2))
    return T


if __name__ == "__main__":
    t0 = time.time()
    tasks = build_tasks()
    print(len(tasks), "tasks", flush=True)
    rc.run_rc(rc.init_uniform(L, 1), f.vonneumann_neighbors(L), R0, TAU0, 0.0, 1.0, 0.0,
              EPS0, K, 2, 0, 1)
    res = []
    with Pool(14) as pool:
        for k, r in enumerate(pool.imap_unordered(run, tasks, chunksize=2)):
            res.append(r)
            if (k + 1) % 100 == 0 or k + 1 == len(tasks):
                print(f"  {k+1}/{len(tasks)} [{time.time()-t0:.0f}s]", flush=True)
    out = {}
    P = [r for r in res if r[0] == "pt"]
    out["pt_par"] = np.array([r[1] for r in P])
    out["pt_C"] = np.array([r[2] for r in P])
    out["pt_Cj"] = np.array([r[3] for r in P])
    out["pt_A"] = np.array([r[4] for r in P])
    out["pt_freq"] = np.array([r[5] for r in P])
    out["pt_corr"] = np.array([r[6] for r in P])
    Lg = [r for r in res if r[0] == "long"]
    out["long_name"] = np.array([r[1] for r in Lg]); out["long_seed"] = np.array([r[2] for r in Lg])
    out["long_vals"] = np.array([r[3:] for r in Lg])
    I = [r for r in res if r[0] == "ic"]
    out["ic_name"] = np.array([r[1] for r in I]); out["ic_frac"] = np.array([r[2] for r in I])
    out["ic_C"] = np.array([r[4] for r in I])
    ts = [r for r in res if r[0] == "ts"][0]
    out["ts_freq"], out["ts_real"] = ts[1], ts[2]
    out["snaps"] = [r for r in res if r[0] == "snap"][0][1]
    a6 = [r for r in res if r[0] == "amc6"][0]
    out["amc6_t"], out["amc6_cfg"] = a6[1], a6[2]
    np.savez("data/figdata.npz", **out)
    print("FIGDATA DONE", round(time.time() - t0), "s", flush=True)
