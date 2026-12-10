from __future__ import annotations
import numpy as np


def fixation_probability(piAA, piAB, piBA, piBB, N, beta):
    s = 0.0
    prod = 1.0
    for i in range(1, N):
        PiA = ((i - 1) * piAA + (N - i) * piAB) / (N - 1)
        PiB = (i * piBA + (N - i - 1) * piBB) / (N - 1)
        prod *= np.exp(-beta * (PiA - PiB))
        s += prod
    return 1.0 / (1.0 + s)


def stationary_distribution(M):
    vals, vecs = np.linalg.eig(M.T)
    k = np.argmin(np.abs(vals - 1.0))
    v = np.real(vecs[:, k])
    v = v / v.sum()
    return v


def build_transition_matrix(payoff, N, beta):
    q = payoff.shape[0]
    M = np.zeros((q, q))
    for i in range(q):
        for j in range(q):
            if i == j:
                continue
            rho = fixation_probability(payoff[j, j], payoff[j, i],
                                       payoff[i, j], payoff[i, i], N, beta)
            M[i, j] = rho / (q - 1)
        M[i, i] = 1.0 - M[i].sum()
    return M


def markov_stationary(payoff, N, beta):
    return stationary_distribution(build_transition_matrix(payoff, N, beta))


def matrix_no_commitment(R, S, T, P, eps1, del1):
    return np.array([
        [R,            R,         S - eps1,    S - del1 - eps1],
        [R,            R,         S,           S - del1       ],
        [T - del1,     T,         P,           P              ],
        [T - del1 - eps1, T - eps1, P,         P              ],
    ], dtype=float)


def matrix_no_punishment(R, S, T, P, eps2, del2):
    return np.array([
        [R - eps2 / 2,  R - eps2, 0, S + del2 - eps2, R - eps2],
        [R,             R,     S,   S,            S       ],
        [0,             T,     P,   P,            P       ],
        [T - del2,      T,     P,   P,            P       ],
        [R,             T,     P,   P,            P       ],
    ], dtype=float)


if __name__ == "__main__":
    R, T, P, S = 3.0, 4.0, 0.0, -1.0
    eps1 = eps2 = 1.0
    del1 = del2 = 3.0
    beta = 0.1
    N = 100

    print("=== (a) No commitment  [CP, C, D, AP] ===  target ~ CP1% C0% D49% AP50%")
    Ma = matrix_no_commitment(R, S, T, P, eps1, del1)
    sd_a = markov_stationary(Ma, N, beta)
    for name, p in zip(["CP", "C", "D", "AP"], sd_a):
        print(f"  {name:4s} {100*p:5.1f}%")

    print("\n=== (b) No punishment [COM, C, D, FAKE, FREE] === target ~ COM53% C10% D20% FAKE7% FREE10%")
    Mb = matrix_no_punishment(R, S, T, P, eps2, del2)
    sd_b = markov_stationary(Mb, N, beta)
    for name, p in zip(["COM", "C", "D", "FAKE", "FREE"], sd_b):
        print(f"  {name:4s} {100*p:5.1f}%")
