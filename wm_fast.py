import numpy as np
from itertools import combinations_with_replacement
from math import factorial, lgamma

NAMES = ["NDD", "NDC", "NCD", "NCC", "ADD", "ADC", "ACD", "ACC"]


def group_payoff(focal, others, p):
    G = len(others) + 1
    r, tau, eps = p["r"], p["tau"], p["eps"]
    alpha, omega, delta = p["alpha"], p["omega"], p["delta"]
    B = G * delta
    members = [focal] + list(others)
    nA = sum(s // 4 for s in members)
    formed = nA >= tau
    act = [((s // 2) % 2) if formed else (s % 2) for s in members]
    nc = sum(act)
    n_comply = sum(1 for s, a in zip(members, act) if s // 4 == 1 and a == 1) if formed else 0
    n_violate = sum(1 for s, a in zip(members, act) if s // 4 == 1 and a == 0) if formed else 0
    pay = r * nc / G - act[0]
    if formed and focal // 4 == 1:
        pay -= eps
        pay += alpha * B / nA
        if act[0] == 1:
            pay += omega * (1 - alpha) * B / n_comply
        else:
            pay -= (1 - omega) * (1 - alpha) * B / n_violate
    return pay


class Replicator:

    def __init__(self, p):
        self.p = p
        G = p["G"]
        combos = list(combinations_with_replacement(range(8), G - 1))
        self.E = np.zeros((len(combos), 8))
        self.coef = np.zeros(len(combos))
        self.P = np.zeros((len(combos), 8))
        self.ACT = np.zeros((len(combos), 8))
        for c, comb in enumerate(combos):
            cnt = np.bincount(comb, minlength=8)
            self.E[c] = cnt
            self.coef[c] = factorial(G - 1) / np.prod([factorial(int(k)) for k in cnt])
            nA_others = sum(s // 4 for s in comb)
            for X in range(8):
                self.P[c, X] = group_payoff(X, comb, p)
                formed = nA_others + X // 4 >= p["tau"]
                self.ACT[c, X] = ((X // 2) % 2) if formed else (X % 2)

    def payoffs(self, x):
        w = self.coef * np.prod(np.power(x[None, :], self.E), axis=1)
        return w @ self.P

    def rhs(self, x):
        Pi = self.payoffs(x)
        return x * (Pi - x @ Pi)

    def jacobian(self, x, h=1e-7):
        J = np.zeros((8, 8))
        for k in range(8):
            d = np.zeros(8); d[k] = h
            J[:, k] = (self.rhs(x + d) - self.rhs(x - d)) / (2 * h)
        return J

    def payoffs_batch(self, X):
        logX = np.log(np.clip(X, 1e-300, None))
        W = self.coef[None, :] * np.exp(logX @ self.E.T)
        return W @ self.P

    def realised_batch(self, X):
        X = np.atleast_2d(X)
        logX = np.log(np.clip(X, 1e-300, None))
        W = self.coef[None, :] * np.exp(logX @ self.E.T)
        return ((W @ self.ACT) * X).sum(1)

    def integrate_batch(self, X0, T, dt=0.1, keep_every=50):
        def f(X):
            Pi = self.payoffs_batch(X)
            return X * (Pi - (X * Pi).sum(1, keepdims=True))
        X = np.asarray(X0, float); X = X / X.sum(1, keepdims=True)
        out = [X.copy()]
        for n in range(int(T / dt)):
            k1 = f(X); k2 = f(X + 0.5 * dt * k1); k3 = f(X + 0.5 * dt * k2); k4 = f(X + dt * k3)
            X = np.clip(X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0, None)
            X /= X.sum(1, keepdims=True)
            if (n + 1) % keep_every == 0:
                out.append(X.copy())
        return np.array(out)

    def integrate(self, x0, T, dt=0.05, keep_every=20):
        x = np.asarray(x0, float); x = x / x.sum()
        out = [x.copy()]
        for n in range(int(T / dt)):
            k1 = self.rhs(x); k2 = self.rhs(x + 0.5 * dt * k1)
            k3 = self.rhs(x + 0.5 * dt * k2); k4 = self.rhs(x + dt * k3)
            x = np.clip(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0, None); x /= x.sum()
            if (n + 1) % keep_every == 0:
                out.append(x.copy())
        return np.array(out)


def _log_hypergeom(Ntot, K, n):
    def lc(a, b):
        if b < 0 or b > a:
            return -np.inf
        return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)
    return np.array([lc(K, k) + lc(Ntot - K, n - k) - lc(Ntot, n) for k in range(n + 1)])


def two_type_payoffs(A, B, Z, p):
    G = p["G"]
    gA = np.array([group_payoff(A, [B] * m + [A] * (G - 1 - m), p) for m in range(G)])
    gB = np.array([group_payoff(B, [B] * m + [A] * (G - 1 - m), p) for m in range(G)])
    PiA = np.zeros(Z); PiB = np.zeros(Z)
    for k in range(1, Z):
        wA = np.exp(_log_hypergeom(Z - 1, k, G - 1))
        wB = np.exp(_log_hypergeom(Z - 1, k - 1, G - 1))
        PiA[k] = wA @ gA; PiB[k] = wB @ gB
    return PiA, PiB


def fixation(A, B, Z, beta, p):
    PiA, PiB = two_type_payoffs(A, B, Z, p)
    logg = -beta * (PiB[1:Z] - PiA[1:Z])
    cums = np.cumsum(logg)
    m = max(0.0, cums.max())
    return float(np.exp(-m) / (np.exp(-m) + np.exp(cums - m).sum()))


def embedded_chain(Z, beta, p, strategies=range(8)):
    S = list(strategies); n = len(S)
    M = np.zeros((n, n))
    for a, A in enumerate(S):
        for b, B in enumerate(S):
            if a != b:
                M[a, b] = fixation(A, B, Z, beta, p) / (n - 1)
        M[a, a] = 1 - M[a].sum()
    vals, vecs = np.linalg.eig(M.T)
    pi = np.real(vecs[:, np.argmin(np.abs(vals - 1))]); pi /= pi.sum()
    return M, pi


def log_fixation(A, B, Z, beta, p):
    PiA, PiB = two_type_payoffs(A, B, Z, p)
    cums = np.cumsum(-beta * (PiB[1:Z] - PiA[1:Z]))
    return -np.logaddexp(0.0, np.logaddexp.reduce(cums))


def stationary_log(Z, beta, p, strategies=range(8)):
    S = list(strategies); n = len(S)
    lP = np.full((n, n), -np.inf)
    for a, A in enumerate(S):
        for b, B in enumerate(S):
            if a != b:
                lP[a, b] = log_fixation(A, B, Z, beta, p) - np.log(n - 1)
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


def coop_of_states():
    return np.array([(s >> 1) & 1 if s >> 2 else s & 1 for s in range(8)], float)


def params(**ov):
    p = dict(G=5, r=3.0, tau=4, eps=0.3, alpha=0.0, omega=1.0, delta=0.0)
    p.update(ov)
    return p
