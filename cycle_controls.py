import numpy as np, time
from multiprocessing import Pool
from numba import njit
from scipy.signal import welch
from sim_lattice_fast import node_payoff, vonneumann_neighbors
from sim_lattice_rc import realised_coop
from lifetime_size import coop_lost
from finitesize import measure_xi

R0, TAU0, EPS0, K = 3.0, 4, 0.3, 0.1
MCS, REC = 8000, 2000
SNAP = 250
MAXLAG = 400
SEEDS = list(range(1, 11))
IACD, IADD, INDD = 6, 4, 0

ROUTES = {
    "alpha_rew": ([0.0, 0.2, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.725, 0.75, 0.7625, 0.775],
                  lambda v: (v, 1.0, 0.3, EPS0, R0)),
    "alpha_pun": ([0.0, 0.4, 0.6, 0.7, 0.75, 0.8, 0.825, 0.85, 0.875, 0.9, 0.95],
                  lambda v: (v, 0.0, 0.3, EPS0, R0)),
    "eps": ([0.0, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6],
            lambda v: (0.0, 1.0, 0.0, v, R0)),
    "eps_comp": ([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                 lambda v: (0.0, 1.0, 0.3, v, R0)),
    "delta": ([0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3],
              lambda v: (0.0, 1.0, v, EPS0, R0)),
    "r": ([2.0, 2.2, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 2.95, 3.0, 3.05, 3.1, 3.2, 3.3, 3.5],
          lambda v: (0.0, 1.0, 0.0, EPS0, v)),
}
SIZE_CASES = [("baseline", 0.0, 0.0), ("compliance", 0.0, 0.3), ("alpha0.75", 0.75, 0.3),
              ("alpha0.80", 0.80, 0.3), ("alpha0.8125", 0.8125, 0.3)]
SIZE_LS = [50, 100, 200]
SIZE_SEEDS = list(range(1, 7))


@njit(cache=True)
def run_full(strat, nbr, r, tau, alpha, omega, delta, eps, K, sweeps, rec_from,
             snap_every, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    nrec = sweeps - rec_from
    freq = np.zeros((nrec, 8))
    real = np.zeros(nrec)
    trans = np.zeros((8, 8), np.int64)
    nsnap = nrec // snap_every
    snaps = np.empty((nsnap, N), np.int8)
    si = 0
    t_lost = -1
    for sw in range(sweeps):
        rec = sw >= rec_from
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
                if rec:
                    trans[strat[i], strat[j]] += 1
                strat[i] = strat[j]
        if t_lost < 0 and coop_lost(strat):
            t_lost = sw
        if rec:
            row = sw - rec_from
            for s in range(N):
                freq[row, strat[s]] += 1.0
            real[row] = realised_coop(strat, nbr, tau)
            if (row + 1) % snap_every == 0 and si < nsnap:
                for s in range(N):
                    snaps[si, s] = strat[s]
                si += 1
    return freq / N, real, trans, snaps[:si], t_lost


def init_uniform(L, seed):
    rng = np.random.default_rng(seed * 100 + 7)
    return rng.integers(0, 8, size=L * L).astype(np.int64)


def xcorr(x, y, maxlag):
    x = x - x.mean(); y = y - y.mean()
    sx, sy = x.std(), y.std()
    out = np.full(2 * maxlag + 1, np.nan)
    if sx < 1e-12 or sy < 1e-12:
        return out
    n = len(x)
    for k, lag in enumerate(range(-maxlag, maxlag + 1)):
        if lag >= 0:
            out[k] = np.mean(x[:n - lag] * y[lag:]) / (sx * sy)
        else:
            out[k] = np.mean(x[-lag:] * y[:n + lag]) / (sx * sy)
    return out


def measures(fr, re, trans, snaps, t_lost, L):
    N = L * L
    nrec = fr.shape[0]
    w = slice(nrec - 3000, None)
    C = float(re[w].mean())
    A = float(np.sqrt(fr[w].var(0).max()))
    xi = measure_xi(snaps[-12:], L) if len(snaps) >= 12 else np.nan
    T = trans.astype(float) / (N * nrec)
    J = np.array([T[IACD, IADD] - T[IADD, IACD],
                  T[IADD, INDD] - T[INDD, IADD],
                  T[INDD, IACD] - T[IACD, INDD]])
    act = float(T.sum())
    xc = np.stack([xcorr(fr[:, IACD], fr[:, IADD], MAXLAG),
                   xcorr(fr[:, IADD], fr[:, INDD], MAXLAG),
                   xcorr(fr[:, INDD], fr[:, IACD], MAXLAG)])
    acf = xcorr(fr[:, IACD], fr[:, IACD], MAXLAG)[MAXLAG:]
    x = fr[:, IACD] - fr[:, IACD].mean()
    if x.std() > 1e-12:
        fq, psd = welch(x, fs=1.0, window="hann", nperseg=2000, noverlap=1000,
                        detrend="linear")
    else:
        fq = np.fft.rfftfreq(2000); psd = np.zeros_like(fq)
    return dict(C=C, A=A, xi=float(xi), J=J, act=act, T=T, xc=xc, acf=acf, psd=psd,
                fq=fq, freq_mean=fr[w].mean(0), lost=int(t_lost))


def task(args):
    kind, name, v, al, om, de, ep, r, L, sd = args
    nbr = vonneumann_neighbors(L)
    st = init_uniform(L, sd)
    fr, re, trans, snaps, t_lost = run_full(st, nbr, r, TAU0, al, om, de, ep, K,
                                            MCS, REC, SNAP, sd)
    out = measures(fr, re, trans, snaps, t_lost, L)
    out.update(kind=kind, name=name, v=v, par=(al, om, de, ep, r), L=L, seed=sd)
    return out


def build_tasks():
    T = []
    for name, (vals, f) in ROUTES.items():
        for v in vals:
            al, om, de, ep, r = f(v)
            for sd in SEEDS:
                T.append(("route", name, v, al, om, de, ep, r, 100, sd))
    for name, al, de in SIZE_CASES:
        for L in SIZE_LS:
            for sd in SIZE_SEEDS:
                T.append(("size", name, float(L), al, 1.0, de, EPS0, R0, L, sd))
    T.sort(key=lambda t: -t[8])
    return T


if __name__ == "__main__":
    t0 = time.time()
    tasks = build_tasks()
    print(len(tasks), "tasks", flush=True)
    nb = vonneumann_neighbors(16)
    run_full(init_uniform(16, 1), nb, R0, TAU0, 0.0, 1.0, 0.0, EPS0, K, 4, 2, 1, 1)
    res = []
    with Pool(14) as pool:
        for k, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            res.append(r)
            if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                print(f"  {k+1}/{len(tasks)} [{time.time()-t0:.0f}s]", flush=True)
    res.sort(key=lambda d: (d["kind"], d["name"], d["v"], d["seed"]))
    out = {}
    for key in ("C", "A", "xi", "act", "lost", "v", "L", "seed"):
        out[key] = np.array([d[key] for d in res])
    out["kind"] = np.array([d["kind"] for d in res])
    out["name"] = np.array([d["name"] for d in res])
    out["par"] = np.array([d["par"] for d in res])
    for key in ("J", "T", "xc", "acf", "psd", "freq_mean"):
        out[key] = np.stack([d[key] for d in res])
    out["fq"] = res[0]["fq"]
    np.savez("data/cycle_controls.npz", **out)

    lines = []
    def e(s=""):
        lines.append(s); print(s)
    e("=== cycle measures along five routes (L=100, 10 runs, last 3000 of 8000 MCS) ===")
    e(" route      value    C      A       xi    J(ACD>ADD,ADD>NDD,NDD>ACD) x1e-3   act   lost")
    for name in ROUTES:
        for v in ROUTES[name][0]:
            m = (out["kind"] == "route") & (out["name"] == name) & np.isclose(out["v"], v)
            ok = m & (out["lost"] < 0)
            Jm = out["J"][ok].mean(0) * 1e3 if ok.any() else np.full(3, np.nan)
            e(f" {name:9s} {v:7.4f}  {out['C'][m].mean():.3f}  {out['A'][ok].mean() if ok.any() else np.nan:.4f}"
              f"  {np.nanmean(out['xi'][ok]) if ok.any() else np.nan:5.2f}  "
              f"{Jm[0]:6.2f} {Jm[1]:6.2f} {Jm[2]:6.2f}   {out['act'][m].mean():.3f}"
              f"  {(out['lost'][m] >= 0).sum()}/{m.sum()}")
    e("\n=== size dependence (6 runs) ===")
    for name, _, _ in SIZE_CASES:
        for L in SIZE_LS:
            m = (out["kind"] == "size") & (out["name"] == name) & (out["L"] == L)
            Jm = out["J"][m].mean(0) * 1e3
            e(f" {name:10s} L={L:3d}: C {out['C'][m].mean():.3f}  A {out['A'][m].mean():.4f}"
              f"+/-{out['A'][m].std(ddof=1):.4f}  A*L {out['A'][m].mean()*L:.2f}  xi {np.nanmean(out['xi'][m]):.2f}"
              f"  J {Jm[0]:.2f} {Jm[1]:.2f} {Jm[2]:.2f} (x1e-3)  lost {(out['lost'][m] >= 0).sum()}")
    try:
        D = np.load("data/figdata.npz")
        P = D["pt_par"]
        dif = []
        for v in (0.0, 0.6, 0.75):
            m1 = (P[:, 0] == 1) & np.isclose(P[:, 1], v) if v > 0 else \
                 (P[:, 0] == 0) & np.isclose(P[:, 1], 0.0) & np.isclose(P[:, 3], 0.3)
            for sd in SEEDS:
                a = m1 & (P[:, 7] == sd)
                b = (out["kind"] == "route") & (out["name"] == "alpha_rew") & \
                    np.isclose(out["v"], v) & (out["seed"] == sd)
                if a.sum() == 1 and b.sum() == 1:
                    dif.append(abs(D["pt_A"][a][0] - out["A"][b][0]) +
                               abs(D["pt_C"][a][0] - out["C"][b][0]))
        e(f"\ncheck vs figdata.npz: {len(dif)} runs compared, largest |dA|+|dC| = {max(dif):.2e}")
    except Exception as ex:
        e(f"\ncheck vs figdata.npz failed: {ex}")
    with open("results/cycle_controls.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("CYCLE_CONTROLS DONE", round(time.time() - t0), "s", flush=True)
