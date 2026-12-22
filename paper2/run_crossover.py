"""Test the newly proposed rotor crossover without assuming its validity."""
import argparse
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal
from model import JModel
from run_stage_a import write_json, write_csv


def rotor_loss(kappa, cutoff, guard=64):
    """Propagate a nonnormalizable formal vector only through finite sections.

The difference U(pi)a-a is measured in the interior, and also in the full
section. Differences between cutoffs/guards are diagnostics, not certificates.
    """
    k = cutoff+guard
    j = np.arange(k, dtype=float)
    off = -.5*kappa*j[1:]/np.sqrt(4*j[1:]**2-1)
    e, v = eigh_tridiagonal(j*(j+1), off, lapack_driver="stevd")
    a = (-1.)**j*np.sqrt(2*(2*j+1))
    c = v.T@a
    # Remove integer-period phases before exponentiation to avoid large angles.
    shifts = e-j*(j+1)
    phase_minus_one = np.expm1(-1j*np.pi*shifts)
    difference = v@(c*phase_minus_one)
    return dict(G_interior=float(np.vdot(difference[:cutoff], difference[:cutoff]).real),
                G_full=float(np.vdot(difference, difference).real),
                cutoff=cutoff, guard=guard,
                last20=float(np.sum(abs(difference[-20:])**2)))


def finite_loss(model):
    # Stable 1-|<psi0|U|psi0>|^2 from U-I, avoiding catastrophic cancellation.
    # Full initial-state tail is exponentially tiny and separately bounded.
    phase = np.expm1(-1j*np.pi*model.n*(model.e-model.d))
    d = model.c*phase
    change_norm = float(np.vdot(d, d).real)
    overlap_change = np.dot(model.c, d)
    loss = change_norm-abs(overlap_change)**2
    return float(loss)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError("Preserve earlier experiment")
    out.mkdir(parents=True)
    sources = {}
    for name in ["model.py", "run_stage_a.py", "run_crossover.py"]:
        path = Path(__file__).resolve().parent/name
        shutil.copy2(path, out/("source_"+name))
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    kappas = [-32., -16., -8., -4., -2., -1., -.5, .5, 1., 2., 4., 8., 16., 32.]
    ns = [256, 1024, 4096, 16384, 65536]
    write_json(out/"protocol.json",dict(
        date="2026-10-20", kappa=kappas, N=ns, delta="kappa/N**2",
        rotor_cutoffs=[128, 256, 512], rotor_guard=64,
        claim="Exploratory crossover conjecture, not proven",
        small_kappa_coefficient=float(np.pi**2/128),
        large_kappa_coefficient_candidate=float(np.pi**2/16),
        source_sha256=sources))
    rotor, finite = [], []
    started = time.perf_counter()
    # Rotor predictions computed and saved before finite-N comparisons.
    for kappa in kappas:
        for k in [128,256,512]:
            row = dict(kappa=kappa, **rotor_loss(kappa,k))
            row["G_over_kappa4"] = row["G_interior"]/kappa**4
            row["G_over_kappa2"] = row["G_interior"]/kappa**2
            rotor.append(row)
    write_csv(out/"rotor_predictions_before_finite_tests.csv",rotor)
    for n in ns:
        for kappa in kappas:
            model = JModel(n,kappa/n**2,int(np.ceil(5*np.sqrt(n)))+1)
            loss = finite_loss(model)
            pred = next(r["G_interior"] for r in rotor if r["kappa"]==kappa and r["cutoff"]==512)
            row = dict(N=n,kappa=kappa,loss=loss,N_loss=n*loss,G_prediction=pred,
                       absolute_error=abs(n*loss-pred),
                       F_from_overlap=float(model.fidelity([np.pi*n])[0]),
                       subtraction_discrepancy=abs(loss-(1-float(model.fidelity([np.pi*n])[0]))),
                       fidelity_bound=model.record(np.pi*n)["fidelity_bound"])
            finite.append(row)
        write_csv(out/"finite_results.csv",finite)
        print(dict(N=n,max_crossover_error=max(r["absolute_error"] for r in finite if r["N"]==n)),flush=True)
    write_json(out/"completion.json",dict(completed=True,seconds=time.perf_counter()-started,
                                         finite_cases=len(finite),rotor_cases=len(rotor)))


if __name__ == "__main__":
    main()
