import numpy as np
from numba import njit
from sim_lattice_fast import node_payoff, vonneumann_neighbors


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


@njit(cache=True)
def run_rc(strat, nbr, r, tau, alpha, omega, delta, eps, K, sweeps, record_from, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    nrec = sweeps - record_from
    freq = np.zeros((nrec, 8))
    real = np.zeros(nrec)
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
        if sw >= record_from:
            row = sw - record_from
            for s in range(N):
                freq[row, strat[s]] += 1.0
            real[row] = realised_coop(strat, nbr, tau)
    return freq / N, real


def init_uniform(L, seed):
    rng = np.random.default_rng(seed * 100 + 7)
    return rng.integers(0, 8, size=L * L).astype(np.int64)


def amplitude(freq):
    return float(np.sqrt(freq.var(0).max()))
