from concurrent.futures import ProcessPoolExecutor

import numpy as np

import wm_err as e

TAUS = (0, 1, 2, 3, 4, 5)
ALPHA = np.round(np.arange(0, 1.0001, 0.1), 1)


def solve(kw):
    p = e.params(**kw)
    pi = e.stationary(100, 10.0, p)
    return np.concatenate([pi, [pi @ e.coop_of_states(p)]])


if __name__ == "__main__":
    none = [dict(tau=t, delta=0.0) for t in TAUS]
    split = [dict(tau=t, delta=0.3, omega=om, alpha=float(a)) for t in TAUS for om in (0.0, 1.0) for a in ALPHA]
    with ProcessPoolExecutor(12) as ex:
        rn = np.array(list(ex.map(solve, none)))
        rs = np.array(list(ex.map(solve, split))).reshape(len(TAUS), 2, len(ALPHA), 9)
    np.savez("data/wm_tau.npz", taus=np.array(TAUS), alpha=ALPHA, none=rn, split=rs)
    for i, t in enumerate(TAUS):
        print(f"tau={t}: none C={rn[i, 8]:.3f} | punish " + " ".join(f"{v:.2f}" for v in rs[i, 0, :, 8])
              + " | reward " + " ".join(f"{v:.2f}" for v in rs[i, 1, :, 8]))
