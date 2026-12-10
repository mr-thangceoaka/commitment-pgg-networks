import numpy as np
from numba import njit


def vonneumann_neighbors(L):
    N = L * L
    nbr = np.empty((N, 4), np.int64)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            nbr[i, 0] = ((x - 1) % L) * L + y
            nbr[i, 1] = ((x + 1) % L) * L + y
            nbr[i, 2] = x * L + (y - 1) % L
            nbr[i, 3] = x * L + (y + 1) % L
    return nbr


@njit(cache=True)
def node_payoff(i, strat, nbr, r, tau, alpha, omega, delta, eps):
    G = 5.0
    B = G * delta
    si = strat[i]
    iA = si // 4
    ji = (si // 2) % 2
    ki = si % 2
    total = 0.0
    for cc in range(5):
        center = i if cc == 0 else nbr[i, cc - 1]
        nA = 0
        for mm in range(5):
            member = center if mm == 0 else nbr[center, mm - 1]
            nA += strat[member] // 4
        formed = nA >= tau
        act_i = ji if formed else ki
        nc = 0
        n_comply = 0
        n_violate = 0
        for mm in range(5):
            member = center if mm == 0 else nbr[center, mm - 1]
            sm = strat[member]
            iam = sm // 4
            actm = ((sm // 2) % 2) if formed else (sm % 2)
            nc += actm
            if formed and iam == 1:
                if actm == 1:
                    n_comply += 1
                else:
                    n_violate += 1
        p = r * nc / G - act_i
        if formed and iA == 1:
            p -= eps
            p += alpha * B / nA
            if act_i == 1 and n_comply > 0:
                p += omega * (1.0 - alpha) * B / n_comply
            elif act_i == 0 and n_violate > 0:
                p -= (1.0 - omega) * (1.0 - alpha) * B / n_violate
        total += p
    return total


@njit(cache=True)
def run_fast(strat, nbr, r, tau, alpha, omega, delta, eps, K, sweeps, record_from, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    nrec = sweeps - record_from
    freq = np.zeros((nrec, 8))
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
    return freq / N


JBIT = np.array([(s // 2) % 2 for s in range(8)])
NAMES = ["NDD", "NDC", "NCD", "NCC", "ADD", "ADC", "ACD", "ACC"]


def coop_series(freq):
    return freq[:, JBIT == 1].sum(1)


if __name__ == "__main__":
    import time
    L = 100
    nbr = vonneumann_neighbors(L)
    rng = np.random.default_rng(0)
    print("AMC Fig-1 check at FULL scale (100x100), reduced MCS for a timing demo:")
    for tau in (2, 3):
        for r in (3.5, 4.0):
            strat = rng.integers(0, 8, size=L * L).astype(np.int64)
            t = time.time()
            freq = run_fast(strat, nbr, r, tau, 0.0, 1.0, 0.0, 0.0, 0.1,
                            3000, 2800, 1)
            coop = coop_series(freq).mean()
            print(f"  tau={tau} r={r}: coop={coop:.2f}  ({time.time()-t:.1f}s for 3000 MCS)")
