"""Reproduce the numerical diagnostics in the revised article and its supplement.

Use a single BLAS thread to reproduce the recorded floating-point run.
The bundled/archived version of the original numerical kernels is required.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import mpmath
import numpy as np
import scipy
from scipy.linalg import eigvalsh, expm


REVISION = Path(__file__).resolve().parents[1]
FIELDS = (-5.5, -2.7, -0.6, 0.6, 2.7, 5.5)
SIZES = (1500, 3002, 6000, 24000, 96000)
REVIVALS = (1, 2, 3)
DYSON_SIZES = (4, 6, 8, 12, 20, 32, 64, 128)
CUTOFF_FIELDS = (-12., -.35, .75, 16.)


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def orthogonality_defect(vectors):
    gram_error = vectors.T @ vectors
    gram_error.flat[::len(gram_error) + 1] -= 1.
    spectrum = eigvalsh(gram_error, check_finite=False, driver="evd")
    return max(abs(spectrum[0]), abs(spectrum[-1]))


def sweep_case(n, field, width, revivals, model_class, rayleigh_shifts):
    retained = int(np.ceil(width * np.sqrt(n))) + 1
    model = model_class(n, field / n**2, retained)
    centered = n * rayleigh_shifts(model.d, model.off, model.v)
    raw_shifts = n * (model.e - model.d)
    normalization = np.linalg.norm(model.c)
    c = model.c / normalization
    defect = orthogonality_defect(model.v)
    polar_distance = defect / (1 + np.sqrt(1 - defect))
    reconstruction = np.linalg.norm(model.v @ c - model.psi0)
    residual = model.residual_rate / normalization
    initial_error = model.initial_distance + reconstruction + polar_distance
    rows = []
    for r in revivals:
        phase_change = r * np.pi * np.linalg.norm(c * (centered - raw_shifts))
        z = np.expm1(-1j * np.pi * r * centered)
        d = c * z
        b = n * np.vdot(d, d).real
        m = n * np.dot(c, d)
        loss = b - abs(m)**2 / n
        actual_change = model.v @ d
        reconstructed_loss = n * (np.vdot(actual_change, actual_change).real
                                  - abs(np.dot(model.psi0, actual_change))**2)
        eta = 2 * initial_error + np.pi * r * n * residual + phase_change
        scaled_bound = n * (2 * np.sqrt(loss / n) * eta + eta**2)
        rows.append(dict(N=n, kappa=field, revival=r, width=width, K=retained,
                         N_loss=loss, B=b, M_real=m.real, M_imag=m.imag,
                         initial_tail=model.tail, initial_distance=model.initial_distance,
                         coefficient_norm=normalization, spectral_orthogonality=defect,
                         polar_distance_bound=polar_distance, reconstruction=reconstruction,
                         weighted_residual=residual, phase_distance_bound=phase_change,
                         eta=eta, scaled_bound=scaled_bound, relative_bound=scaled_bound/loss,
                         reconstruction_difference=abs(loss - reconstructed_loss)))
    return rows


def dyson_case(n, r, formula):
    """Mass-basis Dyson propagation at the actual scaled horizon r*pi."""
    s = n / 4
    m = np.arange(-s, s+1)
    size = m.size
    links = (s - m[:-1]) * (s + m[:-1] + 1)
    h0 = np.diag(-2*m*m + n*n/8 + n/2) + np.diag(links, 1) + np.diag(links, -1)
    coupling = np.diag(-2*m/n)
    generator = np.kron(np.eye(4), h0) + np.kron(np.diag(np.ones(3), -1), coupling)
    initial = np.zeros(4 * size)
    initial[0] = 1
    u = (expm(-1j * r * np.pi * generator) @ initial).reshape(4, size)
    c4 = np.vdot(u[2, 1:], u[2, 1:]).real
    c5 = 2 * np.vdot(u[2, 1:], u[3, 1:]).real
    prediction = formula(n)
    p4, p5 = (r*r*prediction[key] for key in ("c4_kappa", "c5_kappa"))
    return dict(N=n, revival=r, analytic_c4=p4, analytic_c5=p5,
                dyson_c4=c4, dyson_c5=c5, rel_c4=abs(c4/p4-1),
                rel_c5=abs(c5/p5-1), first_order_norm=np.linalg.norm(u[1]))


def compare_quadrature(field, rotor_loss, quadrature_rotor):
    ref = rotor_loss(field, 128, guard=0)["G_full"]
    quadrature = quadrature_rotor(field, 128)
    return dict(kappa=field, dimension=128, G_tridiagonal=ref, **quadrature,
                absolute_discrepancy=abs(ref-quadrature["G"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=REVISION.parent / "paper2")
    parser.add_argument("--output", type=Path, default=REVISION / "data")
    args = parser.parse_args()
    sys.path.insert(0, str(args.baseline.resolve()))
    from model import JModel
    from run_finite_corrections import rayleigh_shifts, rotor_spectral
    from run_crossover import rotor_loss
    from verify_final import high_precision, rotor
    from verify_odd_response import formula
    from verify_rotor import quadrature_rotor
    kernels = ["model.py", "run_stage_a.py", "run_finite_corrections.py",
               "run_crossover.py", "verify_rotor.py", "verify_odd_response.py",
               "verify_final.py"]
    data = args.output.resolve()
    data.mkdir(parents=True, exist_ok=True)
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               mpmath=mpmath.__version__, platform=platform.platform(),
               sizes=SIZES, signed_fields=FIELDS, revivals=REVIVALS,
               cutoff_fields=CUTOFF_FIELDS, dyson_sizes=DYSON_SIZES,
               kernel_sha256={name:hashlib.sha256((args.baseline/name).read_bytes()).hexdigest()
                              for name in kernels})
    start = time.perf_counter()
    curves = []
    for magnitude in np.geomspace(.05, 16., 81):
        for field in (-magnitude, magnitude):
            for k in (512, 1024):
                curves.append(dict(kappa=field, **rotor_spectral(field,k,guard=128)))
    save_csv(data/"diagnostic_rotor_cutoffs.csv", curves)
    print("Computed rotor cutoff sweep", flush=True)
    reference = {(field, r):rotor(field, 1024, r) for field in FIELDS for r in REVIVALS}
    rows = []
    for n in SIZES:
        for field in FIELDS:
            for row in sweep_case(n,field,5,REVIVALS,JModel,rayleigh_shifts):
                g = reference[field,row["revival"]]
                row.update(G=g, relative_error=abs(row["N_loss"]/g-1))
                rows.append(row)
    save_csv(data/"diagnostic_figure2.csv", rows)
    cutoff = [row for field in CUTOFF_FIELDS for width in (4,5,6)
              for row in sweep_case(98304,field,width,(1,),JModel,rayleigh_shifts)]
    save_csv(data/"diagnostic_cutoff.csv", cutoff)
    dyson = [dyson_case(n,r,formula) for n in DYSON_SIZES for r in REVIVALS]
    save_csv(data/"diagnostic_dyson.csv", dyson)
    hp_fields = (-16.,-8.,-2.,-.2,-.05,.05,.2,2.,8.,16.)
    mp = [high_precision(field) for field in hp_fields]
    save_csv(data/"diagnostic_high_precision.csv", mp)
    dvr = [compare_quadrature(field,rotor_loss,quadrature_rotor)
           for field in (-8.,-2.,-.2,.2,2.,8.)]
    save_csv(data/"diagnostic_quadrature.csv", dvr)
    env.update(elapsed_seconds=time.perf_counter()-start)
    (data/"diagnostic_protocol.json").write_text(json.dumps(env, indent=2) + "\n")
    print("Saved 90 finite checks, 12 cutoff checks, 24 Dyson comparisons,"
          " 324 rotor sums, 10 high-precision and 6 quadrature comparisons.", flush=True)


if __name__ == "__main__":
    main()
