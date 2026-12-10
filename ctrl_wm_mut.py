import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

import wm_fast as w
from wm_sim import tables, fitness, Z, BETA, MCS, REC, RUNS

MU = 1e-3


@njit(cache=True)
def run_mu(n0, cnt, pay, con, binom, tot, Z, beta, mu, mcs, rec, seed):
    np.random.seed(seed)
    n = n0.copy()
    f, xx = fitness(n, cnt, pay, con, binom, tot)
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
            if np.random.random() < mu:
                b = np.random.randint(8)
                if b != a:
                    n[a] -= 1
                    n[b] += 1
                    f, xx = fitness(n, cnt, pay, con, binom, tot)
                continue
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
                f, xx = fitness(n, cnt, pay, con, binom, tot)
        if t >= mcs - rec:
            c = 0.0
            for s in range(8):
                c += n[s] * xx[s]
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
        c, f = run_mu(n0, cnt, pay, con, binom, tot, Z, BETA, MU, MCS, REC, int(rng.integers(1, 2 ** 31)))
        cs.append(c)
        fr.append(f)
    return np.array(cs), np.array(fr)


if __name__ == "__main__":
    t0 = time.time()
    pts = [dict(delta=0.0)] + [dict(delta=de, omega=om, alpha=float(a)) for de in (0.3, 1.0) for om in (0.0, 1.0)
                               for a in np.round(np.arange(0, 1.0001, 0.05), 2)]
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(point, pts, chunksize=1))
    np.savez("data/ctrl_wm_mut.npz", par=np.array([[p.get("delta", 0), p.get("omega", 1), p.get("alpha", 0)] for p in pts]),
             C=np.array([r[0] for r in res]), F=np.array([r[1] for r in res]))
    print(f"done {time.time() - t0:.0f} s")
