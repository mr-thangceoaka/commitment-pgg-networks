import numpy as np
from scipy import stats

d = np.load("data/stats_raw.npz")
rng = np.random.default_rng(0)

def cohend(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp

def boot_ci(x, f=np.mean, n=20000, alpha=0.05):
    bs = np.array([f(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

def boot_ratio_ci(num, den, n=20000, alpha=0.05):
    bs = np.array([rng.choice(num, len(num), True).mean() /
                   rng.choice(den, len(den), True).mean() for _ in range(n)])
    return bs.mean(), np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

L = []
def emit(s=""):
    print(s); L.append(s)

base_A, comp_A, peak_A = d["base_A"], d["comp_A"], d["peak_A"]

emit("=== amplitude: baseline vs compliance vs peak (n=20 each) ===")
for nm, x in [("baseline (delta=0)", base_A), ("compliance (alpha=0)", comp_A),
              ("peak (alpha=0.75)", peak_A)]:
    ci = boot_ci(x)
    emit(f"  {nm:22s} mean={x.mean():.4f} sd={x.std(ddof=1):.4f} "
         f"95%CI[{ci[0]:.4f},{ci[1]:.4f}]")

emit("\n-- peak vs baseline (is it '~twice the baseline'?) --")
t, p = stats.ttest_ind(peak_A, base_A, equal_var=False)
r, rci = boot_ratio_ci(peak_A, base_A)
emit(f"  Welch t={t:.2f}, p={p:.2e}; Cohen's d={cohend(peak_A, base_A):.2f}")
emit(f"  amplitude ratio peak/baseline = {r:.2f}  95%CI[{rci[0]:.2f},{rci[1]:.2f}]")

emit("\n-- compliance vs baseline (cycle damped?) --")
t2, p2 = stats.ttest_ind(comp_A, base_A, equal_var=False)
r2, rci2 = boot_ratio_ci(comp_A, base_A)
emit(f"  Welch t={t2:.2f}, p={p2:.2e}; Cohen's d={cohend(comp_A, base_A):.2f}")
emit(f"  amplitude ratio compliance/baseline = {r2:.2f} 95%CI[{rci2[0]:.2f},{rci2[1]:.2f}]")

with open("results/stats_summary.txt", "w") as fh:
    fh.write("\n".join(L) + "\n")
print("\nMAKE_STATS DONE")
