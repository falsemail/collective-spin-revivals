#!/usr/bin/env python3
"""Large-|kappa| behaviour of the rotor loss function G_r(kappa).

Evaluates G_r(kappa) = sum_j c_j^2 |exp(-i r pi (lambda_j - D_j)) - 1|^2 for the
m=0 rotor L_kappa = D + kappa W, with D_j = j(j+1), W_{j,j-1} = -j/(2 sqrt(4j^2-1)),
c_j = <v_j, a>, a_j = (-1)^j sqrt(2(2j+1)).

Conventions follow scripts/response_analysis.py: tridiagonal matrix with K modes,
the first K_use = K/2 modes summed, the shift lambda_j - D_j evaluated by the
centred Rayleigh quotient, and the exact fourth-order tail for modes >= K_use,
  (r^2 pi^2 kappa^4 / 256) [1/(2K_use-1)^2 + 1/(2K_use+1)^2],
added for the remainder.

Outputs (CSV, written next to this script's ../data directory):
  large_k_extended.csv   G_r/(r kappa^2) at |kappa| = 32 ... 1024, r = 1, 2, 3
  asymmetry_scan.csv     normalized asymmetry D_1(k) for intermediate k
  large_k_profile.csv    fraction of G_1 accumulated below j = x |kappa|
Reference constant: pi^2/16.
"""
import csv, os, sys
import numpy as np
from math import pi
from scipy.linalg import eigh_tridiagonal

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def spectrum(kappa, K):
    j = np.arange(K)
    D = j * (j + 1.0)
    jj = np.arange(1, K)
    W = -jj / (2.0 * np.sqrt(4.0 * jj**2 - 1.0))
    lam, V = eigh_tridiagonal(D, kappa * W)
    a = (-1.0) ** j * np.sqrt(2.0 * (2.0 * j + 1.0))
    c2 = (V.T @ a) ** 2
    Ku = K // 2
    Vu = V[:, :Ku]
    # centred Rayleigh quotient for Delta_j = lambda_j - D_j
    Delta = ((D[:, None] - D[None, :Ku]) * Vu**2).sum(0)
    Delta += 2.0 * kappa * np.einsum("i,ij,ij->j", W, Vu[:-1], Vu[1:])
    return c2[:Ku], Delta, Ku


def G_terms(kappa, r, c2, Delta, Ku):
    t = 2.0 * (1.0 - np.cos(r * pi * Delta))
    tail = (r**2 * pi**2 * kappa**4 / 256.0) * (
        1.0 / (2 * Ku - 1) ** 2 + 1.0 / (2 * Ku + 1) ** 2)
    return c2 * t, tail


def write(name, header, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", os.path.normpath(path))


def main():
    ref = pi**2 / 16.0
    rows = []
    cache = {}
    for k in (32, 64, 128, 256, 512, 1024):
        K = 6000 if k >= 512 else 3000
        for sgn in (-1, 1):
            kappa = float(sgn * k)
            c2, Delta, Ku = spectrum(kappa, K)
            cache[kappa] = (c2, Delta, Ku)
            for r in (1, 2, 3):
                terms, tail = G_terms(kappa, r, c2, Delta, Ku)
                G = terms.sum() + tail
                rows.append([kappa, r, K, Ku, G, G / (r * kappa**2),
                             G / (r * kappa**2) - ref])
                print(f"kappa={kappa:7.0f} r={r} G/(r k^2)={G/(r*kappa**2):.5f}")
    write("large_k_extended.csv",
          ["kappa", "r", "K", "K_used", "G", "G_over_r_kappa2",
           "minus_pi2_over_16"], rows)

    # normalized asymmetry at intermediate fields
    rows = []
    for k in (1, 2, 2.7, 4, 5.5, 8, 16, 32, 64, 128, 256, 512, 1024):
        K = 6000 if k >= 512 else 3000
        G = {}
        for sgn in (-1, 1):
            kappa = float(sgn * k)
            c2, Delta, Ku = cache.get(kappa) or spectrum(kappa, K)
            terms, tail = G_terms(kappa, 1, c2, Delta, Ku)
            G[sgn] = terms.sum() + tail
        d1 = (G[1] - G[-1]) / (G[1] + G[-1])
        rows.append([k, G[-1], G[1], d1])
        print(f"k={k:7} G(-k)={G[-1]:.6g} G(+k)={G[1]:.6g} D1={d1:+.5f}")
    write("asymmetry_scan.csv", ["k", "G1_minus_k", "G1_plus_k",
                                  "D1_normalized"], rows)

    # where in j the loss accumulates
    rows = []
    for kappa in (-512.0, 512.0):
        c2, Delta, Ku = cache[kappa]
        terms, tail = G_terms(kappa, 1, c2, Delta, Ku)
        total = terms.sum() + tail
        cum = np.cumsum(terms)
        for x in (0.1, 0.25, 0.5, 1.0, 2.0):
            J = int(x * abs(kappa))
            rows.append([kappa, x, cum[J] / total])
            print(f"kappa={kappa:6.0f} fraction of G_1 below j={x}|kappa|: "
                  f"{cum[J]/total:.4f}")
    write("large_k_profile.csv", ["kappa", "x_j_over_abs_kappa",
                                   "fraction_of_G1"], rows)


if __name__ == "__main__":
    main()
