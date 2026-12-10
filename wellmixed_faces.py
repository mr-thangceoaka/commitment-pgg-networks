import numpy as np
from itertools import combinations
from scipy.optimize import root
import wm_fast as w

N8 = 8
rng = np.random.default_rng(0)
LINES = []


def emit(s=""):
    print(s, flush=True); LINES.append(s)


def face_rest_points(R, S, n_starts):
    S = list(S); k = len(S)
    found = []

    def x_of(y):
        x = np.zeros(N8); x[S[:-1]] = y; x[S[-1]] = 1 - y.sum(); return x

    def F(y):
        Pi = R.payoffs(x_of(y))
        return Pi[S[:-1]] - Pi[S[-1]]

    for _ in range(n_starts):
        y0 = rng.dirichlet(np.ones(k))[:-1]
        sol = root(F, y0, method="hybr", tol=1e-13)
        x = x_of(sol.x)
        if not sol.success or np.any(x[S] <= 1e-7) or np.abs(F(sol.x)).max() > 1e-9:
            continue
        if any(np.abs(x - q).max() < 1e-4 for q in found):
            continue
        found.append(x)
    return found


def face_eigs(R, x, S):
    S = list(S); k = len(S)
    J = R.jacobian(x)[np.ix_(S, S)]
    Q, _ = np.linalg.qr(np.eye(k)[:, :k - 1] - np.ones((k, k - 1)) / k)
    return np.linalg.eigvals(Q.T @ J @ Q)


def corner_graph(R):
    ts = np.linspace(0.002, 0.998, 200)
    edges = []
    for i in range(N8):
        for j in range(N8):
            if i == j:
                continue
            d = []
            for t in ts:
                x = np.zeros(N8); x[i] = 1 - t; x[j] = t
                Pi = R.payoffs(x); d.append(Pi[j] - Pi[i])
            d = np.array(d)
            if np.all(d > 1e-12):
                edges.append((i, j))
    return edges


def directed_cycles(edges):
    adj = {i: [j for a, j in edges if a == i] for i in range(N8)}
    cycles = set()

    def dfs(start, node, path):
        for nx in adj[node]:
            if nx == start and len(path) >= 3:
                c = tuple(path); m = c.index(min(c)); cycles.add(c[m:] + c[:m])
            elif nx not in path and nx > start:
                dfs(start, nx, path + [nx])
    for s in range(N8):
        dfs(s, s, [s])
    return sorted(cycles)


def analyse(label, p, n_starts=12, n_ic=100, T=2000.0):
    R = w.Replicator(p)
    emit(f"=== {label} ===")
    emit("  params: " + ", ".join(f"{k}={p[k]}" for k in ("G", "r", "tau", "eps", "alpha", "omega", "delta")))
    n_faces = n_rest = 0
    rot = []
    for k in range(2, N8 + 1):
        for S in combinations(range(N8), k):
            n_faces += 1
            for x in face_rest_points(R, S, n_starts if k > 2 else 6):
                n_rest += 1
                ev = face_eigs(R, x, S)
                if np.any(np.abs(ev.imag) > 1e-7):
                    rot.append((S, x, ev))
    emit(f"  faces scanned: {n_faces}; relative-interior rest points found: {n_rest}")
    emit(f"  rest points with a complex within-face eigenvalue pair: {len(rot)}")
    for S, x, ev in rot:
        cz = ev[np.abs(ev.imag) > 1e-7]
        emit(f"    face {{{','.join(w.NAMES[s] for s in S)}}}: complex eigs {np.round(cz, 4)}")
    edges = corner_graph(R)
    cyc = directed_cycles(edges)
    emit(f"  corner invasion graph: {len(edges)} strict edges; directed cycles: "
         + (", ".join("->".join(w.NAMES[s] for s in c + (c[0],)) for c in cyc) if cyc else "none"))
    tr = R.integrate_batch(rng.dirichlet(np.ones(N8), size=n_ic), T)
    tail = tr[int(0.8 * len(tr)):]
    tv = np.abs(np.diff(tail, axis=0)).sum(0)
    net = np.abs(tail[-1] - tail[0])
    osc = (tv - net).max(1)
    coop_end = R.realised_batch(tr[-1])
    finals = {}
    for xf in tr[-1]:
        sup = "+".join(w.NAMES[s] for s in np.argsort(xf)[::-1] if xf[s] > 0.05)
        finals[sup] = finals.get(sup, 0) + 1
    emit(f"  integration ({n_ic} random interior ICs, T={T:.0f}): late-time excess "
         f"(non-monotone) variation median {np.median(osc):.1e}, max {osc.max():.1e}; "
         f"ICs ending with realised cooperation >0.5: {np.mean(coop_end > 0.5):.2f}")
    emit("  end states (strategies >5%): " +
         "; ".join(f"{k} x{v}" for k, v in sorted(finals.items(), key=lambda t: -t[1])))
    return dict(n_rest=n_rest, rot=len(rot), cycles=cyc, osc_max=float(osc.max()),
                coop_frac=float(np.mean(coop_end > 0.5)))


if __name__ == "__main__":
    summary = []
    for tau in (4, 3):
        cases = [("institution-free", dict(delta=0.0))]
        cases += [(f"reward omega=1 alpha={a}", dict(delta=0.3, omega=1.0, alpha=a))
                  for a in (0.0, 0.4, 0.75, 0.8, 0.9, 1.0)]
        cases += [(f"punishment omega=0 alpha={a}", dict(delta=0.3, omega=0.0, alpha=a))
                  for a in (0.0, 0.6)]
        for lab, kw in cases:
            res = analyse(f"tau={tau}: {lab}", w.params(tau=tau, **kw))
            summary.append((tau, lab, res))
    emit("\n=== SUMMARY ===")
    for tau, lab, res in summary:
        emit(f"  tau={tau} {lab:28s} rest pts={res['n_rest']:3d} rotating={res['rot']} "
             f"corner cycles={len(res['cycles'])} late excess var max={res['osc_max']:.1e} "
             f"coop-ending ICs={res['coop_frac']:.2f}")
    with open("results/wellmixed_faces.txt", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("WELLMIXED_FACES DONE")
