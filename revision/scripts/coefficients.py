#!/usr/bin/env python3
"""Evaluate the two regularized rotor sums in Appendix A.7 at r=1.

The rotor determines the coefficients. Archived spin results enter only
the final residual check. Cutoff and extrapolation comparisons are empirical
diagnostics. CSV output preserves extra digits for reproducibility.
"""
import csv
import math
import os
from pathlib import Path

# Set the thread counts before loading any linear algebra library.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import eigh_tridiagonal


DATA = Path(__file__).resolve().parents[1] / "data"
SIZES = [384, 768, 3072, 12288, 98304]
FIELDS = (-2, 2)
R = 1


def rotor_sums(kappa, retained, guard):
    """Return running sums of Re C_M, Im C_M and C_B through j=K-1."""
    j = np.arange(retained + guard, dtype=float)
    free = j * (j + 1)
    links = -j[1:] / (2 * np.sqrt(4 * j[1:]**2 - 1))
    levels, vectors = eigh_tridiagonal(free, kappa * links, lapack_driver="stemr")
    v = vectors[:, :retained]
    source = (-1.)**j * np.sqrt(4 * j + 2)
    c_all = source @ vectors
    c = c_all[:retained]

    # Spectral derivatives use all eigenvectors, including guard modes.
    # In column j the coefficient of v_i in v'_j is W_ij/(lambda_j-lambda_i)
    # for i != j, with zero diagonal for real normalized eigenvectors.
    wv = np.zeros_like(v)
    wv[1:] += links[:, None] * v[:-1]
    wv[:-1] += links[:, None] * v[1:]
    matrix = vectors.T @ wv
    level_prime = np.diag(matrix).copy()
    gaps = levels[None, :retained] - levels[:, None]
    np.fill_diagonal(gaps, np.inf)
    c_prime = c_all @ (matrix / gaps)

    # Evaluate Delta_j by centering the Rayleigh quotient on D_j.
    delta = np.sum((free[:, None] - free[None, :retained]) * v**2, axis=0)
    delta += kappa * level_prime
    phase = R * np.pi * delta
    m = c**2 * np.expm1(-1j * phase)
    f = 4 * np.sin(phase / 2)**2
    g = c**2 * f
    g_prime = 2 * c * c_prime * f + 2 * R * np.pi * c**2 * np.sin(phase) * level_prime
    g_dot = 2 * kappa * g_prime - 2 * (1 + levels[:retained] - kappa / 2) * g

    d = R * np.pi * kappa**2 / 16
    inv_j = np.zeros(retained)
    inv_j[1:] = 1 / j[1:retained]  # Both singular counterterms omit j=0.
    offset = np.euler_gamma - np.log(2)
    cm = np.cumsum(m + 2j * d * inv_j) - 1j * d * offset
    cb = np.cumsum(g_dot + 2 * d**2 * inv_j) - d**2 * (1 + offset)
    return np.column_stack((cm.real, cm.imag, cb))


def normalized_coefficients(kappa, constants):
    real, imag, cb = constants
    d = R * np.pi * kappa**2 / 16
    return np.array([2 * d * imag - d**2, cb - real**2 - imag**2]) / kappa**4


def estimates(kappa):
    """Double the matrix dimension, then omit the smallest cutoff."""
    rows = []
    for maximum, guard in ((1024, 64), (2048, 128)):
        sums = rotor_sums(kappa, maximum, guard)
        dimension = maximum + guard
        cutoffs = maximum // np.array([16, 8, 4, 2, 1])
        for k in cutoffs:
            rows.append(("partial", dimension, k, k, 1, sums[k - 1]))
        for count in ((5,) if maximum == 1024 else (4, 5)):
            window = cutoffs[-count:]
            # Scale 1/K for conditioning. The intercept is unchanged.
            x = window[0] / window
            constants = np.polynomial.polynomial.polyfit(x, sums[window - 1], 3)[0]
            rows.append(("cubic", dimension, window[0], maximum, count, constants))
    primary = normalized_coefficients(kappa, rows[-1][-1])
    records = []
    for method, dimension, low, high, count, constants in rows:
        bc = normalized_coefficients(kappa, constants)
        records.append((kappa, R, method, dimension, low, high, count,
                        *constants, *bc, *(bc - primary)))
    return primary, records


def spin_checks(coefficients):
    """Compare the limiting polynomial with all five archived sizes."""
    records = []
    for stem in ("train", "test_size_only"):
        path = DATA / "response_analysis_inputs" / (stem + ".csv")
        with path.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                kappa = float(row["kappa"])
                if kappa not in coefficients:
                    continue
                n = int(row["N"])
                q, g = float(row["N_loss"]), float(row["G"])
                b, c = coefficients[kappa]
                y = n * (q - g) / kappa**4
                x = math.log(n)
                polynomial = -(R * np.pi / 16)**2 * x**2 + b * x + c
                records.append((kappa, R, n, q, g, y, polynomial, y - polynomial))
    if sorted((v[0], v[2]) for v in records) != [(k, n) for k in FIELDS for n in SIZES]:
        raise ValueError("Expected exactly five sizes at each of the two fields")
    return sorted(records)


def write(stem, columns, records):
    path = DATA / (stem + ".csv")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(records)
    print(path.name, len(records), "rows")


def main():
    coefficients, records = {}, []
    for kappa in FIELDS:
        coefficients[kappa], rows = estimates(kappa)
        records.extend(rows)
        print("kappa=%+d  b_inf=%.8f  c_inf=%.8f" % (kappa, *coefficients[kappa]))
    checks = spin_checks(coefficients)
    write("coefficients", "kappa r method dimension K_min K_max points "
          "C_M_real C_M_imag C_B b_inf c_inf b_minus_primary c_minus_primary", records)
    write("coefficients_residuals", "kappa r N Q_N G_r Y_N polynomial residual", checks)


if __name__ == "__main__":
    main()
