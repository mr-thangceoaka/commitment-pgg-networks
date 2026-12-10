import numpy as np
from wellmixed_split import coop, ALPHA

for beta in (10.0, 50.0):
    base, _ = coop(beta, delta=0.0)
    row = [f"beta {beta:g}: none {base:.3f}"]
    for de in (0.3, 1.0):
        for om in (0.0, 1.0):
            c = np.array([coop(beta, delta=de, omega=om, alpha=a)[0] for a in ALPHA])
            drop = ALPHA[np.argmax(c < 0.5)] if (c < 0.5).any() else np.nan
            row.append(f"{'P' if om == 0 else 'R'}{de:g}: alpha0 {c[0]:.3f} mean {c.mean():.3f} first<0.5 {drop}")
    print(" | ".join(row), flush=True)
