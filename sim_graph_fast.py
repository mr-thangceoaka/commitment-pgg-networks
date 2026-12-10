import numpy as np
from numba import njit


def to_csr(adj):
    N = len(adj)
    off = np.zeros(N + 1, np.int64)
    for i in range(N):
        off[i + 1] = off[i] + len(adj[i])
    flat = np.empty(off[-1], np.int64)
    for i in range(N):
        flat[off[i]:off[i + 1]] = np.asarray(adj[i], np.int64)
    deg = np.diff(off)
    return flat, off, deg


@njit(cache=True)
def node_payoff_g(i, strat, nf, no, r, tau, tfrac, alpha, omega, delta, eps):
    si = strat[i]; iA = si // 4; ji = (si // 2) % 2; ki = si % 2
    total = 0.0
    di = no[i + 1] - no[i]
    for ci in range(di + 1):
        c = i if ci == 0 else nf[no[i] + ci - 1]
        dc = no[c + 1] - no[c]
        Ng = dc + 1
        nA = strat[c] // 4
        for m in range(dc):
            nA += strat[nf[no[c] + m]] // 4
        thr = int(np.ceil(tfrac * Ng)) if tfrac > 0.0 else tau
        formed = nA >= thr
        act_i = ji if formed else ki
        nc = 0; n_comply = 0; n_violate = 0
        for mm in range(Ng):
            member = c if mm == 0 else nf[no[c] + mm - 1]
            sm = strat[member]; iam = sm // 4
            actm = ((sm // 2) % 2) if formed else (sm % 2)
            nc += actm
            if formed and iam == 1:
                if actm == 1:
                    n_comply += 1
                else:
                    n_violate += 1
        p = r * nc / Ng - act_i
        if formed and iA == 1:
            p -= eps
            B = Ng * delta
            p += alpha * B / nA
            if act_i == 1 and n_comply > 0:
                p += omega * (1.0 - alpha) * B / n_comply
            elif act_i == 0 and n_violate > 0:
                p -= (1.0 - omega) * (1.0 - alpha) * B / n_violate
        total += p
    return total


@njit(cache=True)
def run_g(strat, nf, no, deg, r, tau, tfrac, alpha, omega, delta, eps, K,
          sweeps, record_from, seed, santos, Dnorm):
    np.random.seed(seed)
    N = strat.shape[0]
    nrec = sweeps - record_from
    freq = np.zeros((nrec, 8))
    for sw in range(sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            di = deg[i]
            if di == 0:
                continue
            j = nf[no[i] + np.random.randint(di)]
            if strat[i] == strat[j]:
                continue
            pi = node_payoff_g(i, strat, nf, no, r, tau, tfrac, alpha, omega, delta, eps)
            pj = node_payoff_g(j, strat, nf, no, r, tau, tfrac, alpha, omega, delta, eps)
            if santos:
                d = pj - pi
                if d > 0.0:
                    m = deg[i] if deg[i] > deg[j] else deg[j]
                    if m < 1:
                        m = 1
                    if np.random.random() < d / (Dnorm * m):
                        strat[i] = strat[j]
            else:
                x = (pi - pj) / K
                if x > 700.0:
                    x = 700.0
                elif x < -700.0:
                    x = -700.0
                if np.random.random() < 1.0 / (1.0 + np.exp(x)):
                    strat[i] = strat[j]
        if sw >= record_from:
            row = sw - record_from
            for s in range(N):
                freq[row, strat[s]] += 1.0
    return freq / N


JBIT = np.array([(s // 2) % 2 for s in range(8)])


def coop(freq):
    return freq[:, JBIT == 1].sum(1).mean()
