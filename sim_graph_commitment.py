from __future__ import annotations
import numpy as np
import networkx as nx

NAMES = ["NDD", "NDC", "NCD", "NCC", "ADD", "ADC", "ACD", "ACC"]
IBIT = np.array([(s >> 2) & 1 for s in range(8)])
JBIT = np.array([(s >> 1) & 1 for s in range(8)])
KBIT = np.array([s & 1 for s in range(8)])


def build_network(kind, n=2500, L=None, m=2, seed=0):
    if kind == "lattice":
        L = L or int(round(np.sqrt(n)))
        G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(L, L, periodic=True))
    elif kind == "scale_free":
        G = nx.barabasi_albert_graph(n, m, seed=seed)
    else:
        raise ValueError(kind)
    return [np.array(sorted(G.neighbors(v)), dtype=np.int64) for v in range(G.number_of_nodes())]


def compute_all_payoffs(strat, adj, groups_of, params):
    N = len(adj); r = params["r"]; tau = params.get("tau", None)
    alpha = params["alpha"]; omega = params["omega"]; delta = params["delta"]; c = params.get("c", 1.0)
    eps = params.get("eps", 0.0)
    pay = np.zeros(N)
    tau_frac = params.get("tau_frac", None)
    for v in range(N):
        M = groups_of[v]
        s = strat[M]
        Ng = M.size
        nA = int(IBIT[s].sum())
        thr = int(np.ceil(tau_frac * Ng)) if tau_frac is not None else tau
        formed = nA >= thr
        act = JBIT[s] if formed else KBIT[s]
        nc = int(act.sum())
        base_share = r * nc / Ng
        contrib = act
        gpay = base_share - c * contrib
        if formed:
            gpay = gpay - eps * IBIT[s]
        if formed and delta > 0.0:
            B = Ng * delta
            commit = IBIT[s].astype(bool)
            comply = commit & (act == 1)
            violate = commit & (act == 0)
            n_comply = int(comply.sum()); n_violate = int(violate.sum())
            inst = np.zeros(Ng)
            if nA > 0:
                inst[commit] += alpha * B / nA
            if n_comply > 0:
                inst[comply] += omega * (1 - alpha) * B / n_comply
            if n_violate > 0:
                inst[violate] -= (1 - omega) * (1 - alpha) * B / n_violate
            gpay = gpay + inst
        pay[M] += gpay
    return pay


def _group_gpay(members, strat, params):
    r = params["r"]; tau = params.get("tau", None); tau_frac = params.get("tau_frac", None)
    alpha = params["alpha"]; omega = params["omega"]; delta = params["delta"]
    c = params.get("c", 1.0); eps = params.get("eps", 0.0)
    s = strat[members]; Ng = members.size
    nA = int(IBIT[s].sum())
    thr = int(np.ceil(tau_frac * Ng)) if tau_frac is not None else tau
    formed = nA >= thr
    act = JBIT[s] if formed else KBIT[s]
    nc = int(act.sum())
    gpay = r * nc / Ng - c * act
    if formed:
        gpay = gpay - eps * IBIT[s]
        if delta > 0.0:
            B = Ng * delta
            commit = IBIT[s].astype(bool)
            comply = commit & (act == 1); violate = commit & (act == 0)
            n_comply = int(comply.sum()); n_violate = int(violate.sum())
            if nA > 0:            gpay[commit] += alpha * B / nA
            if n_comply > 0:      gpay[comply] += omega * (1 - alpha) * B / n_comply
            if n_violate > 0:     gpay[violate] -= (1 - omega) * (1 - alpha) * B / n_violate
    return gpay


def node_payoff(i, strat, adj, groups_of, params):
    total = 0.0
    centres = np.concatenate(([i], adj[i]))
    for centre in centres:
        M = groups_of[centre]
        gp = _group_gpay(M, strat, params)
        total += gp[int(np.where(M == i)[0][0])]
    return total


def run(adj, params, sweeps=1500, record_from=0, seed=1, K=0.1, mu=0.0, init=None,
        return_welfare=False, rule="fermi", per_event=False):
    rng = np.random.default_rng(seed)
    Z = len(adj)
    groups_of = [np.concatenate(([v], adj[v])) for v in range(Z)]
    deg = np.array([a.size for a in adj])
    Dnorm = params["r"] + len(groups_of[0]) * params.get("delta", 0.0) + 1.0
    strat = init.copy() if init is not None else rng.integers(0, 8, size=Z)
    freq_series = []
    wf_series = []
    for sw in range(sweeps):
        if not per_event:
            pay = compute_all_payoffs(strat, adj, groups_of, params)
        for _ in range(Z):
            i = int(rng.integers(Z))
            if adj[i].size == 0:
                continue
            if mu > 0 and rng.random() < mu:
                strat[i] = rng.integers(0, 8); continue
            j = int(adj[i][rng.integers(adj[i].size)])
            if strat[i] == strat[j]:
                continue
            if per_event:
                pi = node_payoff(i, strat, adj, groups_of, params)
                pj = node_payoff(j, strat, adj, groups_of, params)
            else:
                pi, pj = pay[i], pay[j]
            if rule == "santos":
                diff = pj - pi
                if diff > 0:
                    prob = diff / (Dnorm * max(deg[i], deg[j], 1))
                    if rng.random() < min(prob, 1.0):
                        strat[i] = strat[j]
            else:
                if rng.random() < 1.0 / (1.0 + np.exp(np.clip((pi - pj) / K, -700, 700))):
                    strat[i] = strat[j]
        if sw >= record_from:
            freq_series.append(np.bincount(strat, minlength=8) / Z)
            if return_welfare:
                wf_series.append(welfare_of(strat, adj, groups_of, params))
    if return_welfare:
        return np.array(freq_series), strat, np.array(wf_series)
    return np.array(freq_series), strat


def welfare_of(strat, adj, groups_of, params):
    N = len(adj); r = params["r"]; tau = params.get("tau", None)
    alpha = params["alpha"]; omega = params["omega"]; delta = params["delta"]
    c = params.get("c", 1.0); eps = params.get("eps", 0.0)
    tau_frac = params.get("tau_frac", None)
    real = np.zeros(N)
    budget = 0.0
    for v in range(N):
        M = groups_of[v]; s = strat[M]; Ng = M.size
        nA = int(IBIT[s].sum())
        thr = int(np.ceil(tau_frac * Ng)) if tau_frac is not None else tau
        formed = nA >= thr
        act = JBIT[s] if formed else KBIT[s]
        nc = int(act.sum())
        gpay = r * nc / Ng - c * act
        if formed:
            gpay = gpay - eps * IBIT[s]
            if delta > 0.0:
                B = Ng * delta
                commit = IBIT[s].astype(bool)
                n_comply = int((commit & (act == 1)).sum())
                n_violate = int((commit & (act == 0)).sum())
                if nA > 0:                    budget += alpha * B
                if n_comply > 0:              budget += omega * (1 - alpha) * B
                if n_violate > 0:             budget += (1 - omega) * (1 - alpha) * B
        real[M] += gpay
    return real.mean() - budget / N


def cooperation_of(freq):
    return freq[:, JBIT == 1].sum(axis=1)


if __name__ == "__main__":
    adj = build_network("lattice", L=40, seed=0)
    EPS = 0.5
    print(f"Baseline test (delta=0, maintenance cost eps={EPS}) on 40x40 lattice.")
    print("Looking for persistent oscillation (the cycle) vs settling.\n")
    print(f"{'r':>4} {'tau':>4} | {'coopC mean':>10} {'coopC std(last1/3)':>18} | dominant end-strategies")
    for r in (2.5, 3.0, 3.5):
        for tau in (2, 3, 4):
            p = dict(r=r, tau=tau, alpha=0.0, omega=1.0, delta=0.0, c=1.0, eps=EPS)
            fs, strat = run(adj, p, sweeps=900, record_from=0, seed=2, K=0.1)
            coop = fs[:, JBIT == 1].sum(axis=1)
            last = coop[len(coop)*2//3:]
            end = fs[-100:].mean(axis=0)
            dom = ", ".join(f"{NAMES[k]}={end[k]:.2f}" for k in np.argsort(end)[::-1][:3])
            print(f"{r:>4} {tau:>4} | {last.mean():>10.3f} {last.std():>18.4f} | {dom}")
