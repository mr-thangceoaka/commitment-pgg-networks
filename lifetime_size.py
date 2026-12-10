import numpy as np, sys, time
from multiprocessing import Pool
from numba import njit
from sim_lattice_fast import node_payoff, vonneumann_neighbors

R, TAU, EPS, K = 3.0, 4, 0.3, 0.1
ALPHAS = [0.775, 0.7875, 0.80, 0.8125]
LS = [50, 71, 100, 141, 200]
SEEDS = list(range(1, 33))
TMAX = 40000
EXT = dict(ALPHAS=[0.825, 0.85, 0.875, 0.9], LS=[100, 141, 200, 283],
           SEEDS=list(range(1, 17)), TMAX=20000)


@njit(cache=True)
def run_until_lost(strat, nbr, r, tau, alpha, omega, delta, eps, K, sweeps, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    for sw in range(sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            j = nbr[i, np.random.randint(4)]
            if strat[i] == strat[j]:
                continue
            fi = node_payoff(i, strat, nbr, r, tau, alpha, omega, delta, eps)
            fj = node_payoff(j, strat, nbr, r, tau, alpha, omega, delta, eps)
            d = (fi - fj) / K
            if d > 700.0:
                d = 700.0
            elif d < -700.0:
                d = -700.0
            if np.random.random() < 1.0 / (1.0 + np.exp(d)):
                strat[i] = strat[j]
        if coop_lost(strat):
            return sw
    return -1


@njit(cache=True)
def coop_lost(strat):
    nA = 0
    nJ = 0
    nK = 0
    for s in range(strat.shape[0]):
        nA += strat[s] // 4
        nJ += (strat[s] // 2) % 2
        nK += strat[s] % 2
    return nK == 0 and (nJ == 0 or nA == 0)


def init(L, seed):
    rng = np.random.default_rng(seed * 100 + 7)
    return rng.integers(0, 8, size=L * L).astype(np.int64)


def task(args):
    al, L, sd, tmax = args
    st = init(L, sd)
    t = run_until_lost(st, vonneumann_neighbors(L), R, TAU, al, 1.0, 0.3, EPS, K, tmax, sd)
    counts = np.bincount(st, minlength=8)
    return al, L, sd, t, counts


if __name__ == "__main__":
    t0 = time.time()
    ext = len(sys.argv) > 1 and sys.argv[1] == "ext"
    if ext:
        ALPHAS, LS, SEEDS, TMAX = EXT["ALPHAS"], EXT["LS"], EXT["SEEDS"], EXT["TMAX"]
    tag = "_ext" if ext else ""
    tasks = [(a, L, s, TMAX) for a in ALPHAS for L in LS for s in SEEDS]
    tasks.sort(key=lambda x: (-x[1], x[0]))
    run_until_lost(init(16, 1), vonneumann_neighbors(16), R, TAU, 0.8, 1.0, 0.3, EPS, K, 2, 1)
    res = []
    with Pool(14) as pool:
        for k, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            res.append(r)
            if (k + 1) % 40 == 0 or k + 1 == len(tasks):
                print(f"  {k+1}/{len(tasks)} [{time.time()-t0:.0f}s]", flush=True)
    tl = np.full((len(ALPHAS), len(LS), len(SEEDS)), -1, np.int64)
    fc = np.zeros((len(ALPHAS), len(LS), len(SEEDS), 8), np.int64)
    for al, L, sd, t, counts in res:
        idx = (ALPHAS.index(al), LS.index(L), SEEDS.index(sd))
        tl[idx] = t
        fc[idx] = counts
    np.savez(f"data/lifetime_size{tag}.npz", alphas=np.array(ALPHAS), Ls=np.array(LS),
             seeds=np.array(SEEDS), tmax=TMAX, t_lost=tl, final_counts=fc)
    lines = []
    def e(s=""):
        lines.append(s); print(s)
    e(f"=== loss of cooperation vs lattice size ({len(SEEDS)} runs, up to {TMAX} MCS) ===")
    for i, a in enumerate(ALPHAS):
        for j, L in enumerate(LS):
            t = tl[i, j]
            tt = np.where(t < 0, np.inf, t)
            med = np.median(tt)
            e(f" alpha={a:.4f} L={L:3d}: lost by 8e3 {np.mean((t >= 0) & (t < 8000)):.2f}"
              f"  by {TMAX:.0e} {np.mean(t >= 0):.2f}  median "
              + (f"{med:.0f}" if np.isfinite(med) else f">={TMAX}"))
    try:
        lc = np.load("data/lattice_checks.npz")
        same = []
        for i, a in enumerate(ALPHAS):
            key = f"meta_text_{a:.4f}"
            if key in lc.files:
                same.append(np.array_equal(lc[key][:len(SEEDS)], tl[i, LS.index(100)]))
        e(f"\nL=100 identical to lattice_checks.npz: {same}")
    except Exception as ex:
        e(f"\ncheck failed: {ex}")
    with open(f"results/lifetime_size{tag}.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("LIFETIME_SIZE DONE", round(time.time() - t0), "s", flush=True)
