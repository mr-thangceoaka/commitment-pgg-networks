import time
from multiprocessing import Pool

import numpy as np

import sim_graph_ext as x

L = 100
PAIRS = ((6, 4), (6, 0), (4, 0))
CONDS = ((0.0, 1.0, 0.0), (0.3, 1.0, 0.0), (0.3, 1.0, 0.75), (0.3, 0.0, 0.0))
SEEDS = range(1, 6)


def task(args):
    (a, b), (de, om, al), sd = args
    nf, no, deg = x.lattice(L)
    st = np.full(L * L, b, np.int64)
    st[(np.arange(L * L) % L) < L // 2] = a
    fr, me, tl = x.run(st, nf, no, deg, 3.0, 0.0, 4, 0.8, al, om, de, 0.3, 0.1, 0.0, 0, 2000, 0, 10, sd)
    return a, b, de, om, al, sd, fr, me[:, 0]


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(p, c, s) for p in PAIRS for c in CONDS for s in SEEDS]
    with Pool(14) as pool:
        res = pool.map(task, jobs, chunksize=1)
    np.savez("data/ctrl_interfaces.npz", par=np.array([r[:6] for r in res], float),
             freq=np.array([r[6] for r in res]), coop=np.array([r[7] for r in res]))
    lines = ["lattice 100x100, left half first strategy, right half second; frequencies after 2000 MCS (mean of 5 runs)"]
    names = ["NDD", "NDC", "NCD", "NCC", "ADD", "ADC", "ACD", "ACC"]
    for p in PAIRS:
        for c in CONDS:
            sel = [r for r in res if (r[0], r[1]) == p and r[2:5] == c]
            f0 = np.mean([r[6][-1] for r in sel], 0)
            t_half = []
            for r in sel:
                fa = r[6][:, p[0]]
                k = np.where(fa < 0.25)[0] if fa[-1] < 0.5 else np.where(fa > 0.75)[0]
                t_half.append(10 * k[0] if len(k) else np.nan)
            lines.append(f"{names[p[0]]}|{names[p[1]]} delta={c[0]} omega={c[1]} alpha={c[2]}: "
                         f"{names[p[0]]} {f0[p[0]]:.2f} {names[p[1]]} {f0[p[1]]:.2f} others {1 - f0[p[0]] - f0[p[1]]:.2f}; "
                         f"MCS to 0.25/0.75: {np.nanmedian(t_half) if not np.all(np.isnan(t_half)) else 'none'}")
    open("results/ctrl_interfaces.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done {time.time() - t0:.0f} s")
