from itertools import product
from math import comb

import numpy as np

import wm_fast as w

NAMES = w.NAMES


def group_payoff_err(focal, others, p):
    eta = p.get("eta", 0.0)
    members = [focal] + list(others)
    if eta == 0.0:
        return w.group_payoff(focal, others, p)
    total = 0.0
    for flips in product((0, 1), repeat=len(members)):
        k = sum(flips)
        prob = eta ** k * (1 - eta) ** (len(members) - k)
        real = [s ^ 4 if f else s for s, f in zip(members, flips)]
        total += prob * w.group_payoff(real[0], real[1:], p)
    return total


def payoff_table(s, m, p):
    G = p["G"]
    a_s = np.array([group_payoff_err(s, [m] * j + [s] * (G - 1 - j), p) for j in range(G)])
    a_m = np.array([group_payoff_err(m, [m] * j + [s] * (G - 1 - j), p) for j in range(G)])
    return a_s, a_m


def resists(s, m, p, tol=1e-10):
    a_s, a_m = payoff_table(s, m, p)
    for d in a_s - a_m:
        if d > tol:
            return True
        if d < -tol:
            return False
    return False


def is_ess(s, p, tol=1e-10):
    return all(resists(s, m, p, tol) for m in range(8) if m != s)


def ess_set(p, tol=1e-10):
    return [s for s in range(8) if is_ess(s, p, tol)]


def two_type_payoffs(A, B, Z, p):
    G = p["G"]
    gA = np.array([group_payoff_err(A, [B] * m + [A] * (G - 1 - m), p) for m in range(G)])
    gB = np.array([group_payoff_err(B, [B] * m + [A] * (G - 1 - m), p) for m in range(G)])
    PiA = np.zeros(Z)
    PiB = np.zeros(Z)
    for k in range(1, Z):
        wA = np.exp(w._log_hypergeom(Z - 1, k, G - 1))
        wB = np.exp(w._log_hypergeom(Z - 1, k - 1, G - 1))
        PiA[k] = wA @ gA
        PiB[k] = wB @ gB
    return PiA, PiB


def log_fixation(A, B, Z, beta, p):
    PiA, PiB = two_type_payoffs(A, B, Z, p)
    cums = np.cumsum(-beta * (PiB[1:Z] - PiA[1:Z]))
    return -np.logaddexp(0.0, np.logaddexp.reduce(cums))


def stationary(Z, beta, p):
    n = 8
    lP = np.full((n, n), -np.inf)
    for a in range(n):
        for b in range(n):
            if a != b:
                lP[a, b] = log_fixation(a, b, Z, beta, p) - np.log(n - 1)
    for k in range(n - 1, 0, -1):
        s = np.logaddexp.reduce(lP[k, :k])
        lP[:k, k] -= s
        for i in range(k):
            for j in range(k):
                if i != j:
                    lP[i, j] = np.logaddexp(lP[i, j], lP[i, k] + lP[k, j])
    lpi = np.zeros(n)
    for k in range(1, n):
        lpi[k] = np.logaddexp.reduce(lpi[:k] + lP[:k, k])
    lpi -= np.logaddexp.reduce(lpi)
    return np.exp(lpi)


def coop_of_states(p):
    G, tau, eta = p["G"], p["tau"], p.get("eta", 0.0)
    out = np.zeros(8)
    for s in range(8):
        q = (1 - eta) if s >> 2 else eta
        pf = sum(comb(G, n) * q ** n * (1 - q) ** (G - n) for n in range(tau, G + 1))
        out[s] = pf * ((s >> 1) & 1) + (1 - pf) * (s & 1)
    return out


def welfare_of_states(p):
    G = p["G"]
    return np.array([group_payoff_err(s, [s] * (G - 1), p) for s in range(8)])


def params(**ov):
    p = w.params()
    p["eta"] = 0.0
    p.update(ov)
    return p
