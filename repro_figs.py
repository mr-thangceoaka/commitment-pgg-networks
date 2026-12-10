import numpy as np
from numba import njit
import sim_lattice_fast as slf


@njit(cache=True)
def run_from_config(strat, nbr, r, tau, alpha, omega, delta, eps, K, snap_sweeps, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    nsnap = snap_sweeps.shape[0]
    out = np.empty((nsnap, N), np.int8)
    si = 0
    maxsw = snap_sweeps[-1]
    for sw in range(maxsw + 1):
        if si < nsnap and sw == snap_sweeps[si]:
            for s in range(N):
                out[si, s] = strat[s]
            si += 1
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
    return out
