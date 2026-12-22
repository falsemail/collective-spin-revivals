#!/usr/bin/env python3
"""Recompute the additional spin and rotor checks in double precision.

Run once in the large-field environment, then with --shared in the diagnostic
environment to compare two common points. Inputs and outputs are relative to
this script. The calculations give numerical diagnostics, not certified bounds.
"""
import argparse
import csv
import math
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal
from scipy.special import kv


DATA = Path(__file__).resolve().parents[1] / "data"
A = math.pi**2 / 256
LIMIT = math.pi**2 / 16
R = np.arange(1, 4)


def read(stem):
    with (DATA / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(stem, header, rows):
    name = "r2_" + stem + ".csv"
    with (DATA / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)
    print(name, len(rows), "rows", flush=True)


def field_errors():
    """Fit two coefficients per signed field at four sizes, then test one size."""
    train = read("response_analysis_inputs/train")
    test = read("response_analysis_inputs/test_size_only")
    fields = {s * 2.**i for s in (-1, 1) for i in range(-2, 5)}
    if len(test) != len(fields) or {float(v["kappa"]) for v in test} != fields:
        raise ValueError("Expected 14 distinct signed fields")
    rows, errors, normalized = [], [], []
    for v in test:
        k, n = float(v["kappa"]), int(v["N"])
        q, g = float(v["N_loss"]), float(v["G"])
        group = [t for t in train if float(t["kappa"]) == k]
        sizes = np.array([int(t["N"]) for t in group])
        if sorted(sizes) != [384, 768, 3072, 12288] or n != 98304:
            raise ValueError("Unexpected size split")
        x = np.log(sizes)
        y = sizes * np.array([float(t["N_loss"]) - float(t["G"]) for t in group]) / k**4
        b, c = np.polyfit(x, y + A*x**2, 1)
        leading = g - A*k**4*np.log(n)**2/n
        fitted = leading + (b*np.log(n) + c)*k**4/n
        e = abs(np.array([g, leading, fitted]) - q)
        errors.append(e)
        normalized.append(e/g)
        rows.append((k, n, q, g, leading, fitted, b, c, *e, *(e/g), 100*(1-e[1]/e[0])))
    write("field_errors", "kappa N N_loss G1 leading fitted b c "
          "abs_bare abs_leading abs_fitted abs_over_G1_bare abs_over_G1_leading "
          "abs_over_G1_fitted leading_gain_percent", rows)
    ends = np.array([abs(row[0]) == 16 for row in rows])
    summary = []
    for method, err, norm in zip(("bare", "leading", "fitted"),
                                 np.array(errors).T, np.array(normalized).T):
        summary.append((method, n, len(err), err.mean(), err[ends].sum()/err.sum(),
                        err[~ends].mean(), norm.mean(), np.median(norm), norm.max(),
                        np.count_nonzero(err < np.array(errors)[:, 0])))
    write("error_summary", "method N fields mean_abs endpoint_fraction_of_total_abs "
          "mean_abs_excluding_endpoints mean_abs_over_G1 median_abs_over_G1 "
          "max_abs_over_G1 improved_vs_bare", summary)


def figure2_minima():
    rows = []
    grid = read("diagnostic_figure2")
    for power, label in enumerate(("N_loss", "loss")):
        v = min(grid, key=lambda t: float(t["N_loss"])/int(t["N"])**power)
        n, q = int(v["N"]), float(v["N_loss"])
        rows.append((label, n, v["kappa"], v["revival"], q, q/n, v["scaled_bound"]))
    write("figure2_minima", "minimized N kappa r N_loss loss scaled_bound", rows)


def experiment():
    """Balanced ensembles at fixed g. The nominal gT is 100*pi in every run."""
    rows = []
    for n in (100, 98, 102):
        spin = n/4
        m = np.arange(-spin, spin+1)
        delta = -2.7/100**2 if n == 100 else 0.
        diagonal = -2*m*m/n - 2*delta*m + n/8
        off = (spin-m[:-1])*(spin+m[:-1]+1)/n
        energy, vectors = eigh_tridiagonal(diagonal, off)
        for eps in ((-0.0005, 0., 0.0005) if n == 100 else (0.,)):
            gt = 100*np.pi*(1+eps)
            loss = 1-abs(np.dot(vectors[0]**2, np.exp(-1j*gt*energy)))**2
            rows.append((100, n, n//2, delta, eps, gt, loss, loss/n))
    write("experiment", "nominal_N actual_N per_ensemble delta fractional_gT_offset "
          "gT loss loss_over_actual_N", rows)


def bessel():
    """Compare the continuum approximation with the first nominal revival."""
    rows = []
    for v in read("response_analysis_crossover"):
        n, k, mu = int(v["N"]), float(v["kappa"]), float(v["x"])
        if n == 262144:
            z = abs(mu)*np.sqrt(1j*np.pi)/2
            prediction = 1-abs(z*kv(1, z))**2
            loss = 1-float(v["F_at_nominal"])
            rows.append((n, k, mu, 1, prediction, loss, loss-prediction))
    write("bessel", "N kappa mu r bessel_loss spin_loss spin_minus_bessel", rows)


def spectrum(k, n, dimension, keep, driver):
    """Use n=0 for the rotor. Evaluate shifts by a centered Rayleigh quotient."""
    j = np.arange(dimension, dtype=float)
    l = j[1:]
    diagonal = j*(j+1)
    off = -k*l/(2*np.sqrt(4*l*l-1))
    if n:
        off *= np.sqrt((1+2/n)**2-(2*l/n)**2)
    _, u = eigh_tridiagonal(diagonal, off, lapack_driver=driver)
    u = u[:, :keep]
    shift = np.sum((diagonal[:, None]-diagonal[None, :keep])*u**2, axis=0)
    shift += 2*np.einsum("i,ij,ij->j", off, u[1:], u[:-1])
    if n:
        half = n//2
        product = np.r_[1., np.cumprod((half-l+1)/(half+l+1))]
        source = (-1.)**j*np.sqrt(n*(2*j+1)/(half+1)*product)
    else:
        source = (-1.)**j*np.sqrt(4*j+2)
    # Parity conjugates the positive and negative fields. For k>0 the
    # alternating and nonnegative sources give the +k and -k weights.
    weights = np.array([(u.T @ source)**2, (u.T @ abs(source))**2])
    return weights, np.pi*R[:, None]*shift


def tail(k, keep):
    """Quartic rotor tail beginning at index keep."""
    return A*R**2*k**4*((2*keep-1.)**-2 + (2*keep+1.)**-2)


def phase_sums(n, k, keep):
    """Return B_N for spins and G_r for the rotor, for both signs and r=1,2,3."""
    weights, phases = spectrum(k, n, keep+(64 if n else 128), keep, "stemr")
    terms = 4*np.sin(phases/2)**2
    return weights @ terms.T + (0 if n else tail(k, keep))


def slopes():
    n1, n2 = 12288, 98304
    rows = []
    for k in (1., 2., 4.):
        for width, count in ((5, 1536), (6, 2048)):
            g = phase_sums(0, k, count)
            m1, m2 = [math.ceil(width*np.sqrt(n)) for n in (n1, n2)]
            b1, b2 = phase_sums(n1, k, m1), phase_sums(n2, k, m2)
            slope = (n2*(b2-g) - n1*(b1-g))/(k**4*np.log(n2/n1))
            for i, sign in enumerate((1, -1)):
                for j, r in enumerate(R):
                    value, expected = slope[i, j], -A*r**2
                    rows.append((sign*k, r, width, count, m1, m2, n1, n2, g[i, j],
                                 b1[i, j], b2[i, j], value, expected, abs(value/expected-1)))
    write("B_slopes", "kappa r spin_width rotor_retained spin_retained_1 spin_retained_2 "
          "N1 N2 G_r B_N1 B_N2 slope predicted_slope relative_deviation", rows)


def large_field(k, dimension):
    """Follow the large-field scan's cosine convention and default LAPACK driver."""
    m = dimension//2
    weights, phases = spectrum(k, 0, dimension, m, "auto")
    terms = 2*(1-np.cos(phases))
    free = 4*np.arange(m, dtype=float)+2
    return [(terms @ w + tail(k, m))/(R*k**2) for w in (weights[0], free)]


def shared_points(compare):
    versions = (platform.python_version(), np.__version__, scipy.__version__)
    points = {k: large_field(k, 3000)[0] for k in (-32, 32)}
    header = "kappa r K python numpy scipy R"
    rows = [(k, 1, 3000, *versions, g[0]) for k, g in points.items()]
    if compare:
        base = {int(v["kappa"]): v for v in read("r2_shared")}
        comparison = []
        for row in rows:
            v = base[row[0]]
            if int(v["r"]) != row[1] or int(v["K"]) != row[2]:
                raise ValueError("Shared points require r=1 and K=3000")
            comparison.append((*row, v["python"], v["numpy"], v["scipy"], v["R"],
                               abs(row[-1]-float(v["R"]))))
        write("shared_comparison", header + " base_python base_numpy base_scipy base_R "
              "absolute_difference", comparison)
    else:
        write("shared", header, rows)
    return points


def field_checks(shared):
    refs = {(int(float(t["kappa"])), int(t["r"])): float(t["G_over_r_kappa2"])
            for t in read("large_k_extended")}
    cutoff, rows = [], []
    for k in (32, 64, 128, 256, 512, 1024):
        dimension = 3000 if k <= 256 else 6000
        positive, free = large_field(k, dimension)
        negative = shared[-32] if k == 32 else large_field(-k, dimension)[0]
        for signed, ratios in ((-k, negative), (k, positive)):
            for j, r in enumerate(R):
                ratio = refs[signed, r]
                if abs(ratios[j]-ratio) > 1.e-8:
                    raise ValueError(f"Large-field mismatch at kappa={signed}, r={r}")
                # Use the published normalized sum as denominator. With the
                # free weights the result is sign-independent by parity.
                rows.append((signed, r, dimension, dimension//2, ratio, free[j],
                             ratio-free[j], free[j]-LIMIT, abs(free[j]/ratio-1)))
        if k in (32, 128):
            refined = large_field(-k, 4500)[0][1]
            cutoff.append((-k, 2, negative[1], refined, negative[1]-LIMIT,
                           refined-LIMIT, abs(refined-negative[1])))
    write("free_weights", "kappa r K retained R R_free R_minus_R_free "
          "R_free_minus_pi2_over_16 relative_change", rows)
    write("cutoff", "kappa r R_K3000 R_K4500 K3000_minus_pi2_over_16 "
          "K4500_minus_pi2_over_16 absolute_change", cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", action="store_true",
                        help="only compare the current environment with r2_shared.csv")
    args = parser.parse_args()
    points = shared_points(args.shared)
    if not args.shared:
        field_errors()
        figure2_minima()
        experiment()
        bessel()
        slopes()
        field_checks(points)


if __name__ == "__main__":
    main()
