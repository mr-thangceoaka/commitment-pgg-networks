import numpy as np
import wm_fast as w

Z = 100
ALPHA = np.round(np.arange(0, 1.0001, 0.05), 2)
OMEGA = np.round(np.arange(0, 1.0001, 0.2), 1)
DELTA2 = (0.3, 0.6, 1.0)
EPS2 = (0.3, 1.0)
BETAS = (10.0, 1.0)
C = w.coop_of_states()
LINES = []


def emit(s=""):
    print(s, flush=True); LINES.append(s)


def coop(beta, **kw):
    pi = w.stationary_log(Z, beta, w.params(**kw))
    return float(pi @ C), pi


if __name__ == "__main__":
    out = {"alpha": ALPHA, "omega": OMEGA, "delta2": np.array(DELTA2), "eps2": np.array(EPS2),
           "beta": np.array(BETAS)}
    for beta in BETAS:
        tag = f"b{int(beta)}"
        m = np.zeros((len(OMEGA), len(ALPHA))); pis = np.zeros((len(OMEGA), len(ALPHA), 8))
        for i, om in enumerate(OMEGA):
            for j, a in enumerate(ALPHA):
                m[i, j], pis[i, j] = coop(beta, delta=0.3, omega=om, alpha=a)
        out[f"map_{tag}"] = m; out[f"pi_{tag}"] = pis
        emit(f"=== part 1: cooperation, delta=0.3, eps=0.3, beta={beta} (rows omega, cols alpha) ===")
        emit("omega  " + " ".join(f"{a:5.2f}" for a in ALPHA))
        for i, om in enumerate(OMEGA):
            emit(f"{om:4.1f}   " + " ".join(f"{v:5.3f}" for v in m[i]))
        for i, om in enumerate(OMEGA):
            hi = ALPHA[m[i] > 0.5]
            emit(f"  omega={om:.1f}: C(alpha=0)={m[i,0]:.3f}, max {m[i].max():.3f} at alpha="
                 f"{ALPHA[m[i].argmax()]:.2f}, largest alpha with C>0.5: "
                 f"{hi.max() if hi.size else 'none'}")
        for i, om in enumerate(OMEGA):
            for j in (0, 4, 8, 12, 15, 20):
                top = np.argsort(pis[i, j])[::-1][:3]
                emit(f"  omega={om:.1f} alpha={ALPHA[j]:.2f}: " + ", ".join(
                    f"{w.NAMES[s]} {pis[i, j, s]:.2f}" for s in top))
        base, _ = coop(beta, delta=0.0)
        out[f"base_{tag}"] = base
        emit(f"  no institution: C={base:.3f}")
        h = np.zeros((len(EPS2), len(DELTA2), 2, len(ALPHA)))
        emit(f"=== part 2: participation share at larger budget or cost, beta={beta} ===")
        for e, ep in enumerate(EPS2):
            for d, de in enumerate(DELTA2):
                for o, om in enumerate((0.0, 1.0)):
                    h[e, d, o] = [coop(beta, delta=de, eps=ep, omega=om, alpha=a)[0] for a in ALPHA]
                    v = h[e, d, o]; k = v.argmax()
                    emit(f"  eps={ep} delta={de} {'reward' if om else 'punish'}: C(alpha=0)="
                         f"{v[0]:.3f}, max {v[k]:.3f} at alpha={ALPHA[k]:.2f}, gain {v[k]-v[0]:+.3f}")
        out[f"han_{tag}"] = h
    np.savez("data/wellmixed_split.npz", **out)
    with open("results/wellmixed_split.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("WELLMIXED_SPLIT DONE")
