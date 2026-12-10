import numpy as np, time
from numba import njit
import sim_lattice_fast as slf

@njit(cache=True)
def run_with_snaps(strat, nbr, r, tau, alpha, omega, delta, eps, K,
                   sweeps, record_from, snap_every, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    nrec = sweeps - record_from
    freq = np.zeros((nrec, 8))
    n_snap = (sweeps - record_from) // snap_every
    snaps = np.empty((n_snap, N), np.int8)
    si = 0
    for sw in range(sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            j = nbr[i, np.random.randint(4)]
            if strat[i] == strat[j]:
                continue
            fi = slf.node_payoff(i, strat, nbr, r, tau, alpha, omega, delta, eps)
            fj = slf.node_payoff(j, strat, nbr, r, tau, alpha, omega, delta, eps)
            d = (fi - fj) / K
            if d > 700.0:
                d = 700.0
            elif d < -700.0:
                d = -700.0
            if np.random.random() < 1.0 / (1.0 + np.exp(d)):
                strat[i] = strat[j]
        if sw >= record_from:
            row = sw - record_from
            for s in range(N):
                freq[row, strat[s]] += 1.0
            if row > 0 and row % snap_every == 0 and si < n_snap:
                for s in range(N):
                    snaps[si, s] = strat[s]
                si += 1
    return freq / N, snaps[:si]

def radial_corr(field2d):
    m = field2d - field2d.mean()
    if m.std() < 1e-9:
        return None
    S = np.abs(np.fft.fft2(m)) ** 2
    G = np.fft.ifft2(S).real / m.size
    G = np.fft.fftshift(G)
    L = field2d.shape[0]
    cy = L // 2
    yy, xx = np.indices((L, L))
    rr = np.sqrt((xx - cy) ** 2 + (yy - cy) ** 2)
    rmax = L // 2
    rint = rr.astype(int)
    prof = np.array([G[rint == k].mean() for k in range(rmax)])
    return prof / prof[0]

def measure_xi(snaps, L):
    profs = []
    for s in snaps:
        cc = ((s == 6) | (s == 7)).astype(float).reshape(L, L)
        p = radial_corr(cc)
        if p is not None:
            profs.append(p)
    if not profs:
        return np.nan
    C = np.mean(profs, axis=0)
    rfit = min(8, len(C) - 1)
    r = np.arange(1, rfit + 1)
    y = C[1:rfit + 1]
    mask = y > 1e-3
    if mask.sum() < 3:
        return np.nan
    xi = -1.0 / np.polyfit(r[mask], np.log(y[mask]), 1)[0]
    return xi

if __name__ == "__main__":
    t0 = time.time()
    Ls = [24, 32, 48, 64, 80, 100, 128, 160, 200]
    seeds = list(range(1, 7))
    MCS = 8000; REC = MCS - 3000; SNAP = 250
    ampL = np.zeros((len(Ls), len(seeds)))
    xiL = np.zeros((len(Ls), len(seeds)))
    nb = slf.vonneumann_neighbors(16)
    _ = run_with_snaps(np.zeros(256, np.int64), nb, 3.0, 4, 0.0, 1.0, 0.0, 0.3,
                       0.1, 60, 40, 5, 1)
    for li, L in enumerate(Ls):
        nbr = slf.vonneumann_neighbors(L); N = L * L
        for si, sd in enumerate(seeds):
            rng = np.random.default_rng(sd * 100 + 7)
            st = rng.integers(0, 8, size=N).astype(np.int64)
            fr, snaps = run_with_snaps(st, nbr, 3.0, 4, 0.0, 1.0, 0.0, 0.3,
                                       0.1, MCS, REC, SNAP, sd)
            ampL[li, si] = np.sqrt(fr.var(0).max())
            xiL[li, si] = measure_xi(snaps, L)
        print(f"L={L}: amp={ampL[li].mean():.4f}+/-{ampL[li].std(ddof=1):.4f} "
              f"xi={np.nanmean(xiL[li]):.2f}+/-{np.nanstd(xiL[li]):.2f} "
              f"[{time.time()-t0:.0f}s]", flush=True)
    np.savez("data/finitesize.npz", Ls=np.array(Ls), ampL=ampL, xiL=xiL)

    Ls = np.array(Ls, float)
    amp_mean = ampL.mean(1); amp_sd = ampL.std(1, ddof=1)
    x = 1.0 / Ls
    a = np.sum(x * amp_mean) / np.sum(x * x)
    pred = a * x
    ss_res = np.sum((amp_mean - pred) ** 2)
    ss_tot = np.sum((amp_mean - amp_mean.mean()) ** 2)
    R2_origin = 1 - ss_res / ss_tot
    b1, b0 = np.polyfit(x, amp_mean, 1)
    pred2 = b1 * x + b0
    R2_lin = 1 - np.sum((amp_mean - pred2) ** 2) / ss_tot
    xi_mean = np.nanmean(xiL, 1)
    xi_slope = np.polyfit(Ls, xi_mean, 1)[0]
    print(f"\nA ~ a/L (through origin): a={a:.3f}, R^2={R2_origin:.4f}")
    print(f"A ~ a/L + b (free intercept): a={b1:.3f}, b={b0:.4f}, R^2={R2_lin:.4f}")
    print(f"xi mean over L = {np.nanmean(xi_mean):.2f}, slope d(xi)/dL = {xi_slope:.2e} "
          f"(L-independent if ~0)")
    print("FINITESIZE DONE", round(time.time() - t0), "s", flush=True)
