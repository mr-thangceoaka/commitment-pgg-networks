import numpy as np
from itertools import permutations
import wm_fast as w

Z = 100
LOOP = ["ACD", "ADD", "NDD"]
IDX = {n: i for i, n in enumerate(w.NAMES)}
LINES = []


def emit(s=""):
    print(s, flush=True); LINES.append(s)


def loop_edges(J, loop):
    ids = [IDX[n] for n in loop]
    return [J[a, b] for a, b in zip(ids, ids[1:] + ids[:1])]


def report(label, p, beta):
    M, pi = w.embedded_chain(Z, beta, p)
    J = pi[:, None] * M - (pi[:, None] * M).T
    emit(f"=== {label}, beta={beta} ===")
    emit("  pi: " + "  ".join(f"{n} {100*v:.1f}%" for n, v in zip(w.NAMES, pi) if v > 0.005))
    e = loop_edges(J, LOOP)
    emit("  loop " + " -> ".join(LOOP + [LOOP[0]]) + ": edge currents "
         + ", ".join(f"{v:+.2e}" for v in e) + f";  loop flux min = {min(e):+.2e}")
    tot = np.abs(J).sum() / 2
    emit(f"  total |J| = {tot:.2e}; loop flux / total |J| = {min(e)/tot if tot > 0 else 0:+.2f}")
    best = []
    for a, b, c in permutations(range(8), 3):
        if a < b and a < c:
            f = min(J[a, b], J[b, c], J[c, a])
            if f > 0:
                best.append((f, (a, b, c)))
    best.sort(reverse=True)
    for f, cyc in best[:3]:
        emit(f"  top 3-loop {'->'.join(w.NAMES[s] for s in cyc + (cyc[0],))}: flux {f:.2e}")
    return min(e), tot


if __name__ == "__main__":
    out = {}
    for beta in (0.1, 1.0, 10.0):
        out[("base", beta)] = report("institution-free (delta=0)", w.params(delta=0.0), beta)
    for beta in (1.0, 10.0):
        for a in (0.0, 0.75):
            out[(a, beta)] = report(f"reward omega=1, delta=0.3, alpha={a}",
                                    w.params(delta=0.3, omega=1.0, alpha=a), beta)
    with open("results/current_8state.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("CURRENT_8STATE DONE")
