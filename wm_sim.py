import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
from math import comb

import numpy as np
from numba import njit

import wm_fast as w

Z = 100
BETA = 10.0
MCS = 8000
REC = 3000
RUNS = 20


def tables(p):
    G = p["G"]
    combos = list(combinations_with_replacement(range(8), G - 1))
    cnt = np.zeros((len(combos), 8), np.int64)
    pay = np.zeros((8, len(combos)))
    con = np.zeros((8, len(combos)))
    for c, others in enumerate(combos):
        for k in others:
            cnt[c, k] += 1
        nA = sum(s // 4 for s in others)
        for s in range(8):
            pay[s, c] = w.group_payoff(s, list(others), p)
            formed = nA + s // 4 >= p["tau"]
            con[s, c] = ((s // 2) % 2) if formed else (s % 2)
    binom = np.array([[comb(n, k) for k in range(G)] for n in range(Z + 1)], np.float64)
    return cnt, pay, con, binom, float(comb(Z - 1, G - 1))


@njit(cache=True)
def fitness(n, cnt, pay, con, binom, tot):
    f = np.zeros(8)
    x = np.zeros(8)
    m = np.empty(8, np.int64)
    for s in range(8):
        if n[s] == 0:
            continue
        for k in range(8):
            m[k] = n[k]
        m[s] -= 1
        for c in range(cnt.shape[0]):
            pr = 1.0
            for k in range(8):
                if cnt[c, k] > 0:
                    if m[k] < cnt[c, k]:
                        pr = 0.0
                        break
                    pr *= binom[m[k], cnt[c, k]]
            if pr == 0.0:
                continue
            pr /= tot
            f[s] += pr * pay[s, c]
            x[s] += pr * con[s, c]
    return f, x


@njit(cache=True)
def run(n0, cnt, pay, con, binom, tot, Z, beta, mcs, rec, seed):
    np.random.seed(seed)
    n = n0.copy()
    f, x = fitness(n, cnt, pay, con, binom, tot)
    coop = 0.0
    freq = np.zeros(8)
    for t in range(mcs):
        for _ in range(Z):
            u = np.random.randint(Z)
            a = 0
            acc = n[0]
            while u >= acc:
                a += 1
                acc += n[a]
            v = np.random.randint(Z - 1)
            b = 0
            acc = n[0] - (1 if a == 0 else 0)
            while v >= acc:
                b += 1
                acc += n[b] - (1 if a == b else 0)
            if a == b:
                continue
            d = beta * (f[b] - f[a])
            if d > 700.0:
                d = 700.0
            elif d < -700.0:
                d = -700.0
            if np.random.random() < 1.0 / (1.0 + np.exp(-d)):
                n[a] -= 1
                n[b] += 1
                f, x = fitness(n, cnt, pay, con, binom, tot)
        if t >= mcs - rec:
            c = 0.0
            for s in range(8):
                c += n[s] * x[s]
            coop += c / Z
            for s in range(8):
                freq[s] += n[s] / Z
    return coop / rec, freq / rec


def point(kw):
    p = w.params(**kw)
    cnt, pay, con, binom, tot = tables(p)
    rng = np.random.default_rng(abs(hash(tuple(sorted(kw.items())))) % (2 ** 32))
    cs, fr = [], []
    for k in range(RUNS):
        n0 = np.bincount(rng.integers(0, 8, Z), minlength=8).astype(np.int64)
        c, f = run(n0, cnt, pay, con, binom, tot, Z, BETA, MCS, REC, int(rng.integers(1, 2 ** 31)))
        cs.append(c)
        fr.append(f)
    return np.array(cs), np.array(fr)


def grid():
    heat = [dict(delta=0.3, omega=float(o), alpha=float(a)) for o in np.round(np.arange(0, 1.0001, 0.2), 1)
            for a in np.round(np.arange(0, 1.0001, 0.2), 1)]
    taus = [dict(tau=t, delta=0.0) for t in range(6)]
    taus += [dict(tau=t, delta=0.3, omega=om, alpha=float(a)) for t in range(6) for om in (0.0, 1.0)
             for a in np.round(np.arange(0, 1.0001, 0.1), 1)]
    budget = [dict(delta=de, eps=0.3, omega=om, alpha=float(a)) for de in (0.3, 0.6, 1.0) for om in (0.0, 1.0)
              for a in np.round(np.arange(0, 1.0001, 0.05), 2)]
    return heat, taus, budget


if __name__ == "__main__":
    heat, taus, budget = grid()
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        for kw in (dict(delta=0.3, omega=1.0, alpha=0.0), dict(delta=0.3, omega=0.0, alpha=0.0), dict(delta=0.0)):
            c, f = point(kw)
            print(kw, "coop %.3f +- %.3f" % (c.mean(), c.std()), "freq", np.round(f.mean(0), 2))
        sys.exit()
    allp = heat + taus + budget
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(point, allp, chunksize=2))
    C = np.array([r[0] for r in res])
    F = np.array([r[1] for r in res])
    np.savez("data/wm_sim.npz", C=C, F=F, nheat=len(heat), ntau=len(taus), nbudget=len(budget),
             par=np.array([[kw.get("tau", 4), kw.get("delta", 0.0), kw.get("eps", 0.3), kw.get("omega", 1.0),
                            kw.get("alpha", 0.0)] for kw in allp]))
    print("saved", C.shape)
