from __future__ import annotations
import numpy as np
from math import comb

STRAT_NAMES = ["NDD", "NDC", "NCD", "NCC", "ADD", "ADC", "ACD", "ACC"]
IJK = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


def _binom_pmf(n, p):
    if n < 0:
        return np.array([1.0])
    ks = np.arange(n + 1)
    if p <= 0.0:
        out = np.zeros(n + 1); out[0] = 1.0; return out
    if p >= 1.0:
        out = np.zeros(n + 1); out[n] = 1.0; return out
    logc = np.array([np.log(comb(n, k)) for k in ks])
    logpmf = logc + ks * np.log(p) + (n - ks) * np.log1p(-p)
    return np.exp(logpmf)


def expected_payoff(X, x, params):
    N = params["N"]; r = params["r"]; tau = params["tau"]
    alpha = params["alpha"]; omega = params["omega"]; delta = params["delta"]
    c = params.get("c", 1.0)
    eps = params.get("eps", 0.0)
    B = N * delta

    iX, jX, kX = IJK[X]
    xA = x[4:].sum()
    xN = x[:4].sum()
    qJ_A = (x[6] + x[7]) / xA if xA > 0 else 0.0
    qK_A = (x[5] + x[7]) / xA if xA > 0 else 0.0
    qJ_N = (x[2] + x[3]) / xN if xN > 0 else 0.0
    qK_N = (x[1] + x[3]) / xN if xN > 0 else 0.0

    pay = 0.0
    pm_m = _binom_pmf(N - 1, xA)
    for m in range(N):
        w = pm_m[m]
        if w == 0.0:
            continue
        nA = m + iX
        formed = (nA >= tau)
        if formed:
            focal_contrib = jX
            E_nc = focal_contrib + m * qJ_A + (N - 1 - m) * qJ_N
            p = (r / N) * E_nc - c * focal_contrib
            if iX == 1:
                p -= eps
            if iX == 1:
                p += alpha * B / nA
                pm_cc = _binom_pmf(m, qJ_A)
                if jX == 1:
                    pool = omega * (1 - alpha) * B
                    if pool > 0:
                        for cc in range(m + 1):
                            n_comply = cc + 1
                            p += pm_cc[cc] * pool / n_comply
                else:
                    pool = (1 - omega) * (1 - alpha) * B
                    if pool > 0:
                        for cc in range(m + 1):
                            n_violate = (m - cc) + 1
                            p -= pm_cc[cc] * pool / n_violate
        else:
            focal_contrib = kX
            E_nc = focal_contrib + m * qK_A + (N - 1 - m) * qK_N
            p = (r / N) * E_nc - c * focal_contrib
        pay += w * p
    return pay


def payoff_vector(x, params):
    return np.array([expected_payoff(X, x, params) for X in range(8)])


def replicator_rhs(x, params):
    Pi = payoff_vector(x, params)
    return x * (Pi - x @ Pi)


def integrate(x0, params, T=2000.0, dt=0.05):
    x = np.array(x0, dtype=float)
    x = x / x.sum()
    traj = [x.copy()]
    steps = int(T / dt)
    for _ in range(steps):
        k1 = replicator_rhs(x, params)
        k2 = replicator_rhs(x + 0.5 * dt * k1, params)
        k3 = replicator_rhs(x + 0.5 * dt * k2, params)
        k4 = replicator_rhs(x + dt * k3, params)
        x = x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        x = np.clip(x, 0, None); x = x / x.sum()
        traj.append(x.copy())
    return np.array(traj)


def default_params(**ov):
    p = dict(N=5, r=3.0, tau=3, alpha=0.0, omega=1.0, delta=0.0, c=1.0, eps=0.5)
    p.update(ov)
    return p


if __name__ == "__main__":
    idx = {n: i for i, n in enumerate(STRAT_NAMES)}

    p = default_params(N=5, r=3.0, tau=6, delta=0.0)
    x = integrate(np.ones(8) / 8, p, T=3000)[-1]
    print("Sanity 1 (plain PGG, no commitment): expect k=0 defectors win")
    for n in STRAT_NAMES:
        if x[idx[n]] > 0.01:
            print(f"   {n} {x[idx[n]]:.3f}")
    kC = sum(x[i] for i in range(8) if IJK[i][2] == 1)
    print(f"   frequency of k=C (cooperate-if-no-commitment) = {kC:.3f}  (expect ~0)")

    p2 = default_params(N=5, r=3.0, tau=3, alpha=0.3, omega=1.0, delta=1.0)
    x2 = integrate(np.ones(8) / 8, p2, T=3000)[-1]
    print("\nSanity 2 (institution reward, alpha=0.3, delta=1): expect committers/ACC up")
    for n in STRAT_NAMES:
        if x2[idx[n]] > 0.01:
            print(f"   {n} {x2[idx[n]]:.3f}")
    committers = x2[4:].sum()
    print(f"   total committers (i=A) = {committers:.3f}")
