import numpy as np

import wm_fast as w
import wm_sim as s

rng = np.random.default_rng(1)
for kw in (dict(delta=0.3, omega=1.0, alpha=0.2), dict(delta=0.6, omega=0.0, alpha=0.5, tau=3)):
    p = w.params(**kw)
    cnt, pay, con, binom, tot = s.tables(p)
    n = np.bincount(rng.integers(0, 8, s.Z), minlength=8).astype(np.int64)
    f, x = s.fitness(n, cnt, pay, con, binom, tot)
    pop = np.repeat(np.arange(8), n)
    worst = 0.0
    for st in range(8):
        if n[st] == 0:
            continue
        idx = np.where(pop == st)[0][0]
        rest = np.delete(pop, idx)
        draws = np.array([rng.choice(rest, 4, replace=False) for _ in range(40000)])
        mc = np.mean([w.group_payoff(st, list(d), p) for d in draws])
        worst = max(worst, abs(mc - f[st]))
    print(kw, "max |exact - Monte Carlo| =", round(worst, 4))
