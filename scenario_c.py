from __future__ import annotations
import numpy as np
from reproduce_aaai2016 import (
    matrix_no_punishment, build_transition_matrix, stationary_distribution,
)


def probability_current(M, pi):
    F = pi[:, None] * M
    return F - F.T


class Strat:
    def __init__(self, name, proposes, accepts, coop_commit, coop_plain, punish):
        self.name = name
        self.proposes = proposes
        self.accepts = accepts
        self.coop_commit = coop_commit
        self.coop_plain = coop_plain
        self.punish = punish


STRATS = [
    Strat("COM",     True,  True,  True,  "C", "none"),
    Strat("C",       False, True,  True,  "C", "none"),
    Strat("D",       False, False, False, "D", "none"),
    Strat("CP",      False, True,  True,  "C", "social"),
    Strat("AP",      False, False, False, "D", "anti"),
    Strat("FREE-AP", False, True,  True,  "D", "anti"),
    Strat("FAKE-AP", False, True,  False, "D", "anti"),
]


def base_pd(xc, yc, R, S, T, P):
    if xc and yc:   return R
    if xc and not yc: return S
    if not xc and yc: return T
    return P


def plain_pd(X, Y, R, S, T, P, eps1, del1):
    xc, yc = (X.coop_plain == "C"), (Y.coop_plain == "C")
    p = base_pd(xc, yc, R, S, T, P)
    if Y.punish == "social" and not xc: p -= del1
    if Y.punish == "anti"   and xc:     p -= del1
    if X.punish == "social" and not yc: p -= eps1
    if X.punish == "anti"   and yc:     p -= eps1
    return p


def pay(X, Y, R, S, T, P, eps1, del1, eps2, del2):
    deal = (X.proposes and Y.accepts) or (Y.proposes and X.accepts)
    if deal:
        xc, yc = X.coop_commit, Y.coop_commit
        p = base_pd(xc, yc, R, S, T, P)
        if X.proposes and Y.proposes: p -= eps2 / 2
        elif X.proposes:              p -= eps2
        x_violates, y_violates = (not xc), (not yc)
        if x_violates and not y_violates: p -= del2
        if y_violates and not x_violates: p += del2
        return p
    if X.proposes or Y.proposes:
        return 0.0
    return plain_pd(X, Y, R, S, T, P, eps1, del1)


def matrix_c(R, S, T, P, eps1, del1, eps2, del2):
    q = len(STRATS)
    M = np.zeros((q, q))
    for i, X in enumerate(STRATS):
        for j, Y in enumerate(STRATS):
            M[i, j] = pay(X, Y, R, S, T, P, eps1, del1, eps2, del2)
    return M


if __name__ == "__main__":
    R, T, P, S = 3.0, 4.0, 0.0, -1.0
    eps1 = eps2 = 1.0
    del1 = del2 = 3.0
    beta, N = 0.1, 100
    names = [s.name for s in STRATS]

    payoff = matrix_c(R, S, T, P, eps1, del1, eps2, del2)
    Mc = build_transition_matrix(payoff, N, beta)
    pi = stationary_distribution(Mc)

    print("=== scenario (c): commitment + punishment ===")
    print("target Fig 1c ~ CP66% COM12% C3% D6% AP7% FREE-AP3% FAKE-AP4%")
    for n, p in zip(names, pi):
        print(f"  {n:8s} {100*p:5.1f}%")
    coop = pi[names.index("COM")] + pi[names.index("C")] + pi[names.index("CP")]
    print(f"  cooperation (COM+C+CP) = {100*coop:.1f}%   (paper ~81%)")

    def cycle3_circulation(M, nm):
        pi_ = stationary_distribution(M)
        J = probability_current(M, pi_)
        idx = {n: k for k, n in enumerate(nm)}
        coop_set = {"COM", "C", "CP"}
        defset = [k for n, k in idx.items() if n not in coop_set]
        com, c = idx["COM"], idx["C"]
        coopnodes = [idx[n] for n in coop_set if n != "COM" and n in idx]
        Jcomc = sum(J[com, k] for k in coopnodes)
        Jcdef = sum(J[k, d] for k in coopnodes for d in defset)
        Jdefcom = sum(J[d, com] for d in defset)
        return Jcomc + Jcdef + Jdefcom, np.abs(J).sum() / 2

    Mb = build_transition_matrix(
        matrix_no_punishment(R, S, T, P, eps2, del2), N, beta)
    circ_b, tot_b = cycle3_circulation(Mb, ["COM", "C", "D", "FAKE", "FREE"])
    circ_c, tot_c = cycle3_circulation(Mc, names)

    print("\n=== cycle contrast (COM -> cooperators -> DEF -> COM) ===")
    print(f"  (b) commitment only     : circulation = {circ_b:+.4f}   total|J| = {tot_b:.4f}")
    print(f"  (c) commitment + punish : circulation = {circ_c:+.4f}   total|J| = {tot_c:.4f}")
