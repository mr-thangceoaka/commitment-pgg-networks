import numpy as np
from itertools import combinations
import wm_fast as w
from wellmixed_faces import face_rest_points, face_eigs

LINES = []


def emit(s=""):
    print(s, flush=True); LINES.append(s)


def study(label, p):
    R = w.Replicator(p)
    emit(f"=== {label} ===")
    hits = 0
    for k in (3, 4, 5, 6, 7, 8):
        for S in combinations(range(8), k):
            for x in face_rest_points(R, S, 12):
                ev = face_eigs(R, x, S)
                if not np.any(np.abs(ev.imag) > 1e-7):
                    continue
                hits += 1
                S = list(S)
                Pi = R.payoffs(x); lam = Pi - x @ Pi
                out = [s for s in range(8) if s not in S]
                inv = [(w.NAMES[s], lam[s]) for s in out if lam[s] > 1e-9]
                fs = "{" + ",".join(w.NAMES[s] for s in S) + "}"
                emit(f"  face {fs} at " + ", ".join(f"{w.NAMES[s]}={x[s]:.3f}" for s in S))
                emit(f"    within-face eigs {np.round(ev, 4)}")
                emit("    invaded from outside by: " +
                     (", ".join(f"{n} ({v:+.3f})" for n, v in inv) if inv else "none (saturated)"))
                x0 = x.copy(); d = np.zeros(8); d[S] = np.random.default_rng(1).normal(0, 1, len(S))
                d[S] -= d[S].mean(); x0 = np.clip(x0 + 2e-3 * d / np.abs(d).max(), 1e-9, None)
                x0[out] = 0.0
                tr = R.integrate_batch(x0[None, :], 3000.0)[:, 0, :]
                tail = tr[int(0.8 * len(tr)):]
                amp = tail[:, S].std(0).max()
                mn = tail[:, S].min()
                verdict = ("damped to the rest point" if amp < 1e-4 and np.abs(tr[-1] - x).max() < 1e-3
                           else "spirals out to the face boundary" if mn < 1e-4
                           else f"sustained oscillation on the face (s.d. {amp:.3f})")
                emit(f"    within-face flow: {verdict}; end "
                     + ", ".join(f"{w.NAMES[s]}={tr[-1][s]:.3f}" for s in S if tr[-1][s] > 1e-3))
                xf0 = x0.copy(); xf0[out] = 1e-3 / len(out); xf0 /= xf0.sum()
                trf = R.integrate_batch(xf0[None, :], 3000.0)[:, 0, :]
                tailf = trf[int(0.8 * len(trf)):]
                emit(f"    full system from there: late s.d. {tailf.std(0).max():.1e}; end "
                     + ", ".join(f"{w.NAMES[s]}={trf[-1][s]:.3f}" for s in range(8) if trf[-1][s] > 0.01))
    if hits == 0:
        emit("  no rotating rest point on any face")


if __name__ == "__main__":
    for tau in (4, 3):
        study(f"tau={tau}: institution-free", w.params(tau=tau, delta=0.0))
        for a in (0.0, 0.4, 0.75, 0.8, 0.9, 1.0):
            study(f"tau={tau}: reward omega=1 alpha={a}", w.params(tau=tau, delta=0.3, omega=1.0, alpha=a))
        for a in (0.0, 0.6):
            study(f"tau={tau}: punishment omega=0 alpha={a}",
                  w.params(tau=tau, delta=0.3, omega=0.0, alpha=a))
    with open("results/wellmixed_rotating.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("WELLMIXED_ROTATING DONE")
