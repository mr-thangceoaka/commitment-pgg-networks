import numpy as np, time
import sim_lattice_fast as f

L = 100; nbr = f.vonneumann_neighbors(L); N = L * L
MCS = 8000; REC = MCS - 3000

def run_metrics(al, om, de, eps, seed):
    rng = np.random.default_rng(seed * 100 + 7)
    st = rng.integers(0, 8, size=N).astype(np.int64)
    fr = f.run_fast(st, nbr, 3.0, 4, al, om, de, eps, 0.1, MCS, REC, seed)
    coop = float(f.coop_series(fr).mean())
    amp = float(np.sqrt(fr.var(0).max()))
    a, b = fr[:, 6], fr[:, 0]
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else np.nan
    return coop, amp, corr

def sweep(al, om, de, eps, seeds):
    C = np.empty(len(seeds)); A = np.empty(len(seeds)); R = np.empty(len(seeds))
    for i, sd in enumerate(seeds):
        C[i], A[i], R[i] = run_metrics(al, om, de, eps, sd)
    return C, A, R

if __name__ == "__main__":
    t0 = time.time()
    out = {}

    seeds20 = list(range(1, 21))
    print("[i] baseline / compliance / peak (20 seeds each)", flush=True)
    base_C, base_A, base_R = sweep(0.0, 1.0, 0.0, 0.3, seeds20)
    comp_C, comp_A, comp_R = sweep(0.0, 1.0, 0.3, 0.3, seeds20)
    peak_C, peak_A, peak_R = sweep(0.75, 1.0, 0.3, 0.3, seeds20)
    out.update(base_A=base_A, base_C=base_C, base_R=base_R,
               comp_A=comp_A, comp_C=comp_C, peak_A=peak_A, peak_C=peak_C)
    print(f"  baseline amp {base_A.mean():.4f}+/-{base_A.std(ddof=1):.4f}", flush=True)
    print(f"  compliance amp {comp_A.mean():.4f}+/-{comp_A.std(ddof=1):.4f}", flush=True)
    print(f"  peak(0.75) amp {peak_A.mean():.4f}+/-{peak_A.std(ddof=1):.4f}", flush=True)
    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)

    seeds12 = list(range(1, 13))
    alphas = [0.55, 0.60, 0.65, 0.70, 0.725, 0.75, 0.775, 0.80, 0.85, 0.90]
    sweepA = np.empty((len(alphas), len(seeds12)))
    sweepC = np.empty((len(alphas), len(seeds12)))
    print("[ii] dense alpha sweep (12 seeds)", flush=True)
    for j, al in enumerate(alphas):
        C, A, R = sweep(al, 1.0, 0.3, 0.3, seeds12)
        sweepA[j] = A; sweepC[j] = C
        print(f"  a={al:.3f}: amp={A.mean():.4f}+/-{A.std(ddof=1):.4f} coop={C.mean():.3f}", flush=True)
    out.update(alphas=np.array(alphas), sweepA=sweepA, sweepC=sweepC)
    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)

    seeds48 = list(range(1, 49))
    bist = {}
    print("[iii] bistable region (48 seeds)", flush=True)
    for al in [0.78, 0.80, 0.82]:
        C, A, R = sweep(al, 1.0, 0.3, 0.3, seeds48)
        bist[f"bist_C_{al}"] = C
        print(f"  a={al:.2f}: coop per-run range [{C.min():.3f},{C.max():.3f}] "
              f"mean {C.mean():.3f} sd {C.std(ddof=1):.3f}", flush=True)
    out.update(bist)
    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)

    np.savez("data/stats_raw.npz", **out)
    print("STATS_RIGOROUS DONE", round(time.time() - t0), "s", flush=True)
