import numpy as np
import wm_fast as w

rng = np.random.default_rng(3)
LINES = []


def emit(s=""):
    print(s, flush=True); LINES.append(s)


if __name__ == "__main__":
    emit("=== institution-free, tau = ceil(0.8 G), r/G = 0.6 ===")
    for G in (3, 5, 7, 9):
        p = w.params(G=G, r=0.6 * G, tau=int(np.ceil(0.8 * G)), delta=0.0)
        R = w.Replicator(p)
        fin = R.integrate_batch(rng.dirichlet(np.ones(8), size=40), 3000.0)[-1]
        c = R.realised_batch(fin)
        emit(f"  G={G} tau={p['tau']} r={p['r']:.1f}: realised cooperation over 40 ICs: "
             f"max {c.max():.2e}, mean {c.mean():.2e}")
    emit("\n=== punishment omega=0, alpha=0, delta=0.3, G=5 (independent replicate of the")
    emit("    wellmixed_faces.py end-state count, fresh random initial conditions) ===")
    for tau in (4, 3):
        p = w.params(tau=tau, delta=0.3, omega=0.0, alpha=0.0)
        R = w.Replicator(p)
        fin = R.integrate_batch(rng.dirichlet(np.ones(8), size=100), 3000.0)[-1]
        c = R.realised_batch(fin)
        emit(f"  tau={tau}: fraction of 100 ICs ending cooperative (realised >0.5): "
             f"{np.mean(c > 0.5):.2f}; collapsed (<0.05): {np.mean(c < 0.05):.2f}")
    with open("results/wellmixed_coop.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("WELLMIXED_COOP DONE")
