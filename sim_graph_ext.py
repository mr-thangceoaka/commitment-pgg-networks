import numpy as np
import networkx as nx
from numba import njit

from sim_graph_fast import to_csr


@njit(cache=True)
def group_threshold(Ng, tau, tfrac):
    return int(np.ceil(tfrac * Ng)) if tfrac > 0.0 else tau


@njit(cache=True)
def node_payoff(i, strat, nf, no, r, rscale, tau, tfrac, alpha, omega, delta, eps, norm):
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
        formed = nA >= group_threshold(Ng, tau, tfrac)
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
        rg = rscale * Ng if rscale > 0.0 else r
        p = rg * nc / Ng - act_i
        if formed and iA == 1:
            p -= eps
            B = Ng * delta
            p += alpha * B / nA
            if act_i == 1 and n_comply > 0:
                p += omega * (1.0 - alpha) * B / n_comply
            elif act_i == 0 and n_violate > 0:
                p -= (1.0 - omega) * (1.0 - alpha) * B / n_violate
        total += p
    if norm:
        total /= (di + 1)
    return total


@njit(cache=True)
def measure(strat, nf, no, tau, tfrac):
    N = strat.shape[0]
    num = 0.0; den = 0.0; formed_groups = 0.0; acc_memberships = 0.0
    for c in range(N):
        dc = no[c + 1] - no[c]; Ng = dc + 1
        nA = strat[c] // 4
        for m in range(dc):
            nA += strat[nf[no[c] + m]] // 4
        formed = nA >= group_threshold(Ng, tau, tfrac)
        if formed:
            formed_groups += 1.0
        acc_memberships += nA
        for mm in range(Ng):
            a = c if mm == 0 else nf[no[c] + mm - 1]
            s = strat[a]
            num += ((s // 2) % 2) if formed else (s % 2)
            den += 1.0
    return num / den, formed_groups / N, acc_memberships / den


@njit(cache=True)
def run(strat, nf, no, deg, r, rscale, tau, tfrac, alpha, omega, delta, eps, K, mu, norm,
        sweeps, record_from, every, seed):
    np.random.seed(seed)
    N = strat.shape[0]
    nrec = (sweeps - record_from + every - 1) // every
    freq = np.zeros((nrec, 8))
    meas = np.zeros((nrec, 3))
    t_lost = -1
    row = 0
    for sw in range(sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            if mu > 0.0 and np.random.random() < mu:
                strat[i] = np.random.randint(8)
                continue
            di = deg[i]
            if di == 0:
                continue
            j = nf[no[i] + np.random.randint(di)]
            if strat[i] == strat[j]:
                continue
            pi = node_payoff(i, strat, nf, no, r, rscale, tau, tfrac, alpha, omega, delta, eps, norm)
            pj = node_payoff(j, strat, nf, no, r, rscale, tau, tfrac, alpha, omega, delta, eps, norm)
            x = (pi - pj) / K
            if x > 700.0:
                x = 700.0
            elif x < -700.0:
                x = -700.0
            if np.random.random() < 1.0 / (1.0 + np.exp(x)):
                strat[i] = strat[j]
        if t_lost < 0 and mu == 0.0:
            nA = 0; nJ = 0; nK = 0
            for s in range(N):
                nA += strat[s] // 4; nJ += (strat[s] // 2) % 2; nK += strat[s] % 2
            if nK == 0 and (nJ == 0 or nA == 0):
                t_lost = sw
        if sw >= record_from and (sw - record_from) % every == 0:
            for s in range(N):
                freq[row, strat[s]] += 1.0
            a, b, c = measure(strat, nf, no, tau, tfrac)
            meas[row, 0] = a; meas[row, 1] = b; meas[row, 2] = c
            row += 1
    return freq / N, meas, t_lost


def lattice(L):
    adj = []
    for y in range(L):
        for x in range(L):
            adj.append(sorted([((y - 1) % L) * L + x, ((y + 1) % L) * L + x, y * L + (x - 1) % L, y * L + (x + 1) % L]))
    return to_csr(adj)


def network(kind, n, seed):
    if kind == "lattice":
        return lattice(int(round(np.sqrt(n))))
    if kind == "sf":
        G = nx.barabasi_albert_graph(n, 2, seed=seed)
    elif kind == "sfrew":
        G = nx.barabasi_albert_graph(n, 2, seed=seed)
        nx.double_edge_swap(G, nswap=10 * G.number_of_edges(), max_tries=10 ** 7, seed=seed)
    elif kind == "rr":
        G = nx.random_regular_graph(4, n, seed=seed)
    else:
        raise ValueError(kind)
    return to_csr([sorted(G.neighbors(v)) for v in range(n)])
