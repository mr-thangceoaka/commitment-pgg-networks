import sys, time
import numpy as np
from multiprocessing import Pool
import sim_lattice_rc as rc
import sim_lattice_fast as f
from cycle_controls import run_full, measures, init_uniform, MCS, REC, SNAP
from lifetime_size import coop_lost

L, R0, K, EPS0 = 100, 3.0, 0.1, 0.3
EPS_LARGE = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.35, 1.4, 1.45, 1.5, 1.6, 1.7, 1.8, 1.9, 1.95, 2.0]
EPS_EX = [0.1, 0.5, 1.0]
TAUS = [0, 1, 2, 3, 4, 5]
ALPHA = np.round(np.arange(0, 1.0001, 0.1), 1)
OMEGA = (0.0, 1.0)


def cycle_task(args):
    tau, al, om, de, ep, sd = args
    nbr = f.vonneumann_neighbors(L)
    st = init_uniform(L, sd)
    fr, re, trans, snaps, t_lost = run_full(st, nbr, R0, tau, al, om, de, ep, K,
                                            MCS, REC, SNAP, sd)
    out = measures(fr, re, trans, snaps, t_lost, L)
    out.update(par=(tau, al, om, de, ep), seed=sd)
    return out


def example_task(ep):
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, 1)
    fr, re = rc.run_rc(st, nbr, R0, 4, 0.0, 1.0, 0.0, ep, K, 4000, 0, 1)
    st = rc.init_uniform(L, 1)
    f.run_fast(st, nbr, R0, 4, 0.0, 1.0, 0.0, ep, K, 3000, 2999, 1)
    snaps = [st.copy()]
    for k in range(12):
        f.run_fast(st, nbr, R0, 4, 0.0, 1.0, 0.0, ep, K, 25, 24, 1000 + k)
        snaps.append(st.copy())
    return ep, fr, re, np.array(snaps, np.int8)


def budget_task(args):
    tau, om, al, sd = args
    nbr = f.vonneumann_neighbors(L)
    st = rc.init_uniform(L, sd)
    fr, re = rc.run_rc(st, nbr, R0, tau, al, om, 0.3, EPS0, K, 8000, 5000, sd)
    return (tau, om, al, sd, float(re.mean()), rc.amplitude(fr), fr.mean(0),
            np.bincount(st, minlength=8), bool(coop_lost(st)))


def pack(res):
    out = {k: np.array([d[k] for d in res]) for k in ("C", "A", "xi", "act", "lost", "seed")}
    out["par"] = np.array([d["par"] for d in res])
    for k in ("J", "freq_mean"):
        out[k] = np.stack([d[k] for d in res])
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["eps", "examples", "tau"]
    t0 = time.time()
    lines = []
    def e(s=""):
        lines.append(s); print(s, flush=True)
    names = {0: "NDD", 4: "ADD", 6: "ACD", 7: "ACC", 5: "ACD?"}
    with Pool(14) as pool:
        if "eps" in parts:
            tasks = [(4, 0.0, 1.0, 0.0, ep, sd) for ep in EPS_LARGE for sd in range(1, 11)]
            res = pool.map(cycle_task, tasks, chunksize=1)
            P = pack(res); np.savez("data/checks_eps.npz", **P)
            e(f"=== eps beyond 0.6, no institution (10 runs) [{time.time()-t0:.0f}s]")
            e("  eps     C      ACD    ADD    NDD    other  A       J(x1e-3)  lost")
            for ep in EPS_LARGE:
                m = np.isclose(P["par"][:, 4], ep)
                F = P["freq_mean"][m].mean(0)
                e(f"  {ep:4.1f}  {P['C'][m].mean():.3f}  {F[6]:.3f}  {F[4]:.3f}  {F[0]:.3f}"
                  f"  {1-F[[0,4,6]].sum():.3f}  {P['A'][m].mean():.4f}  "
                  f"{P['J'][m].mean()*1e3:6.2f}   {(P['lost'][m] >= 0).sum()}/10")
                e("        all 8: " + " ".join(f"{x:.3f}" for x in F))
        if "examples" in parts:
            res = pool.map(example_task, EPS_EX, chunksize=1)
            res.sort(key=lambda x: x[0])
            np.savez("data/checks_examples.npz", eps=np.array(EPS_EX),
                     ts_freq=np.stack([r[1] for r in res]), ts_real=np.stack([r[2] for r in res]),
                     snaps=np.stack([r[3] for r in res]))
            e(f"=== example runs eps = {EPS_EX} [{time.time()-t0:.0f}s]")
            for ep, fr, re, _ in res:
                w = slice(1000, None)
                e(f"  eps={ep}: C {re[w].mean():.3f}  ACD {fr[w,6].mean():.3f}  ADD "
                  f"{fr[w,4].mean():.3f}  NDD {fr[w,0].mean():.3f}  A {rc.amplitude(fr[w]):.4f}")
        if "tau" in parts:
            tasks = [(tau, 0.0, 1.0, 0.0, EPS0, sd) for tau in TAUS for sd in range(1, 11)]
            res = pool.map(cycle_task, tasks, chunksize=1)
            P = pack(res)
            jobs = [(tau, om, al, sd) for tau in TAUS for om in OMEGA for al in ALPHA
                    for sd in range(6)]
            rb = pool.map(budget_task, jobs, chunksize=1)
            shp = (len(TAUS), len(OMEGA), len(ALPHA), 6)
            Cb = np.zeros(shp); Ab = np.zeros(shp); fq = np.zeros(shp + (8,))
            fin = np.zeros(shp + (8,), int); lost = np.zeros(shp, bool)
            for tau, om, al, sd, c, a, m, cnt, lo in rb:
                i = (TAUS.index(tau), OMEGA.index(om), int(np.argmin(np.abs(ALPHA - al))), sd)
                Cb[i], Ab[i], fq[i], fin[i], lost[i] = c, a, m, cnt, lo
            np.savez("data/checks_tau.npz", taus=np.array(TAUS), omega=np.array(OMEGA),
                     alpha=ALPHA, C=Cb, A=Ab, freq=fq, final=fin, lost=lost,
                     **{"noinst_" + k: v for k, v in P.items()})
            e(f"=== tau, no institution, eps=0.3 (10 runs) [{time.time()-t0:.0f}s]")
            for tau in TAUS:
                m = P["par"][:, 0] == tau
                F = P["freq_mean"][m].mean(0)
                e(f"  tau={tau}: C {P['C'][m].mean():.3f}  A {P['A'][m].mean():.4f}  "
                  f"J {P['J'][m].mean()*1e3:6.2f}e-3  lost {(P['lost'][m] >= 0).sum()}/10  "
                  "freq " + " ".join(f"{x:.3f}" for x in F))
            e(f"=== tau, budget split at delta=0.3 (6 runs) [{time.time()-t0:.0f}s]")
            for t, tau in enumerate(TAUS):
                for o, om in enumerate(OMEGA):
                    v = Cb[t, o].mean(1)
                    e(f"  tau={tau} {'reward    ' if om else 'punishment'}: " +
                      " ".join(f"{x:.2f}" for x in v) +
                      f"   gain {v.max()-v[0]:+.3f} at alpha={ALPHA[v.argmax()]:.1f}")
            try:
                ref = np.load("data/lattice_budget.npz")
                d = float(np.abs(ref["C"][0] - Cb[TAUS.index(4)]).max())
                e(f"  check tau=4 vs lattice_budget.npz (delta=0.3): max |dC| = {d:.2e}")
            except Exception as ex:
                e(f"  check vs lattice_budget.npz failed: {ex}")
    with open("results/checks.txt", "a") as fh:
        fh.write(f"--- run {time.strftime('%Y-%m-%d %H:%M')} parts {parts}\n" +
                 "\n".join(lines) + "\n")
    print("REVIEW8 DONE", round(time.time() - t0), "s", flush=True)
