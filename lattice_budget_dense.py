import numpy as np, time
from multiprocessing import Pool
import sim_lattice_rc as rc
import sim_lattice_fast as f
from lifetime_size import coop_lost

L, R0, TAU0, EPS0, K = 100, 3.0, 4, 0.3, 0.1
DELTA = (0.3, 0.6, 1.0)
OMEGA = (0.0, 1.0)
ALPHA = np.round(np.arange(0, 1.0001, 0.025), 3)
SEEDS = range(6)


def one(args):
    de, om, al, sd = args
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, sd)
    fr, re = rc.run_rc(st, nbr, R0, TAU0, al, om, de, EPS0, K, 8000, 5000, sd)
    return (de, om, al, sd, float(re.mean()), rc.amplitude(fr), fr.mean(0),
            np.bincount(st, minlength=8), bool(coop_lost(st)))


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(de, om, al, sd) for de in DELTA for om in OMEGA for al in ALPHA for sd in SEEDS]
    with Pool(14) as pool:
        res = pool.map(one, jobs, chunksize=1)
    shp = (len(DELTA), len(OMEGA), len(ALPHA), len(SEEDS))
    Cc = np.zeros(shp); A = np.zeros(shp); fq = np.zeros(shp + (8,))
    fin = np.zeros(shp + (8,), int); lost = np.zeros(shp, bool)
    for de, om, al, sd, c, a, m, cnt, lo in res:
        i = (DELTA.index(de), OMEGA.index(om), int(np.argmin(np.abs(ALPHA - al))), sd)
        Cc[i], A[i], fq[i], fin[i], lost[i] = c, a, m, cnt, lo
    np.savez("data/lattice_budget_dense.npz", delta=np.array(DELTA), omega=np.array(OMEGA),
             alpha=ALPHA, C=Cc, A=A, freq=fq, final=fin, lost=lost)
    lines = ["cooperation (mean +/- s.d. over six runs) and runs that lost cooperation, "
             "r=3, tau=4, eps=0.3, L=100"]
    for d, de in enumerate(DELTA):
        for o, om in enumerate(OMEGA):
            v = Cc[d, o].mean(1)
            lines.append(f"=== delta={de} {'reward' if om else 'punishment'}: C(alpha=0)={v[0]:.3f}, "
                         f"max {v.max():.3f} at alpha={ALPHA[v.argmax()]:.1f}, gain {v.max()-v[0]:+.3f}")
            for a, al in enumerate(ALPHA):
                lines.append(f"  alpha={al:.1f}: C {v[a]:.3f}+/-{Cc[d, o, a].std():.3f}  "
                             f"A {A[d, o, a].mean():.4f}  lost {lost[d, o, a].sum()}/6")
    try:
        ref = np.load("data/figdata.npz", allow_pickle=True)
        par, pc = ref["pt_par"], ref["pt_C"]
        diffs = []
        for a, al in enumerate(ALPHA):
            for sd in SEEDS:
                k = [n for n, p in enumerate(par) if p[0] == 1 and abs(p[1] - al) < 1e-9
                     and p[2] == 1.0 and abs(p[3] - 0.3) < 1e-9 and p[7] == sd]
                if k:
                    diffs.append(abs(pc[k[0]] - Cc[0, 1, a, sd]))
        lines.append(f"check vs figdata.npz alpha sweep: {len(diffs)} runs compared, largest "
                     f"|dC| = {max(diffs) if diffs else float('nan'):.2e}")
    except Exception as exc:
        lines.append(f"check vs figdata.npz skipped: {exc}")
    with open("results/lattice_budget_dense.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"LATTICE_BUDGET DONE {time.time() - t0:.0f} s")
