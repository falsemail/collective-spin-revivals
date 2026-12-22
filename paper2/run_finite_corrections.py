"""Frozen train/validation/test experiment; stable spectral phase extraction.

Outputs retain every specified case. The learning task is exploratory: a
surrogate for finite-N corrections, not a solver for arbitrary quantum states.
"""
import argparse
import hashlib
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal
from model import JModel, mass_basis_reference
from run_stage_a import write_json, write_csv


def rayleigh_shifts(diagonal, off, vectors):
    """Compute lambda_j-D_j without subtracting two large eigenvalues."""
    k = len(diagonal)
    shifts = np.empty(k)
    for start in range(0, k, 64):
        end = min(start+64, k)
        v = vectors[:, start:end]
        norm = np.sum(v*v, axis=0)
        shifts[start:end] = (
            np.sum((diagonal[:, None]-diagonal[None, start:end])*v*v, axis=0)
            + 2*np.sum(off[:, None]*v[:-1]*v[1:], axis=0))/norm
    return shifts


def rotor_spectral(kappa, cutoff=768, guard=128):
    k = cutoff+guard
    j = np.arange(k, dtype=float)
    diagonal = j*(j+1)
    off = -.5*kappa*j[1:]/np.sqrt(4*j[1:]**2-1)
    e, v = eigh_tridiagonal(diagonal, off, lapack_driver="stevd")
    shift = rayleigh_shifts(diagonal, off, v)
    a = (-1.)**j*np.sqrt(2*(2*j+1))
    c = v.T@a
    z = np.expm1(-1j*np.pi*shift)
    g = float(np.sum(c[:cutoff]**2*abs(z[:cutoff])**2))
    # Exact tail of the fourth-order coefficient, not a nonperturbative bound.
    tail4 = np.pi**2*kappa**4/256*((2*cutoff-1)**-2+(2*cutoff+1)**-2)
    return dict(G_spectral=g, quartic_tail=tail4, G_corrected=g+tail4,
                cutoff=cutoff, guard=guard,
                max_phase_refinement=float(np.max(abs(shift-(e-diagonal)))))


def finite_components(n, kappa, width=5.):
    started = time.perf_counter()
    m = JModel(n, kappa/n**2, int(np.ceil(width*np.sqrt(n)))+1)
    shift = rayleigh_shifts(m.d, m.off, m.v)*n
    z = np.expm1(-1j*np.pi*shift)
    weights = m.c**2
    # Normalize a rounding-sized norm defect, and retain it in the record.
    weights /= weights.sum()
    capital_m = n*np.dot(weights,z)
    capital_b = n*np.dot(weights,abs(z)**2)
    q = capital_b-abs(capital_m)**2/n
    eta = m.state_bound(np.pi*n)+m.initial_distance
    loss = max(0.,float(q/n))
    sharper_bound = 2*np.sqrt(loss)*eta+eta**2
    record = m.record(np.pi*n)
    record.update(kappa=kappa, N_loss=float(q), B=float(capital_b),
                  M_real=float(capital_m.real), M_imag=float(capital_m.imag),
                  phase_projection=float(abs(capital_m)**2/n),
                  scaled_loss_bound=float(n*sharper_bound),
                  stable_identity_error=float(abs(2*capital_m.real+capital_b)),
                  phase_refinement=float(np.max(abs(shift-n*(m.e-m.d)))),
                  seconds=time.perf_counter()-started)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError("Do not overwrite an experiment")
    out.mkdir(parents=True)
    train_k = [s*x for s in [-1,1] for x in [.25,.5,1,2,4,8,16]]
    val_k = [s*x for s in [-1,1] for x in [.4,.8,1.6,3.2,6.4,12.8]]
    test_k = [s*x for s in [-1,1] for x in [.35,.75,1.5,3,6,12]]
    protocol = dict(
        purpose="Finite-size phase decomposition and structured surrogate comparison",
        date="2026-10-20",
        train=dict(N=[384,768,3072,12288],kappa=train_k),
        validation=dict(N=[1536,6144],kappa=val_k),
        test=dict(N=[24576,98304],kappa=test_k),
        test_size_only=dict(N=[98304],kappa=train_k),
        old_data_use="All stage A/B results are development, not held-out data",
        baseline_models=["G only","G with proposed leading log^2/N term",
                         "log expansion with degree 3,5,7 polynomial coefficient interpolation",
                         "log expansion with cubic spline coefficient interpolation",
                         "log expansion with RBF coefficient interpolation"],
        neural_model=dict(architecture=[1,16,16,2],activation="tanh",
                          coefficient_targets="b(kappa),c(kappa) fitted at each train kappa",
                          input="kappa/16",seeds=[20261020,20261021,20261022],
                          regularization=[1e-4,.01,.1],
                          optimizer="deterministic L-BFGS, max 1500 iterations",
                          selection="minimum validation absolute N-scaled loss error"),
        correction="N_loss=G+kappa^4/N*(-pi^2/256*log(N)^2+b(kappa)*log(N)+c(kappa))",
        correction_status="Hypothesis; only fixed-kappa convergence is being proved",
        metrics=["MAE of N_loss","maximum absolute N_loss error",
                 "relative error with denominator max(G,1e-8)"],
        reference="rotor spectral K=768 plus exact quartic tail; K=1536 check",
        truncation="ceil(5 sqrt(N))+1; algebraic residual bound evaluated in float",
        tests_must_remain_unread_until_model_selection=True,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    hashes={}
    for name in ["model.py","run_stage_a.py","run_finite_corrections.py"]:
        src=Path(__file__).resolve().parent/name
        shutil.copy2(src,out/("source_"+name))
        hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
    protocol["source_sha256"]=hashes
    write_json(out/"protocol.json",protocol)
    started=time.perf_counter()
    rotor=[]
    for kappa in sorted(set(train_k+val_k+test_k)):
        for cutoff in [768,1536]:
            rotor.append(dict(kappa=kappa,**rotor_spectral(kappa,cutoff)))
    write_csv(out/"rotor_reference.csv",rotor)
    for split in ["train","validation","test","test_size_only"]:
        rows=[]
        for n in protocol[split]["N"]:
            for kappa in protocol[split]["kappa"]:
                row=finite_components(n,kappa)
                g=next(r["G_corrected"] for r in rotor
                       if r["kappa"]==kappa and r["cutoff"]==1536)
                row.update(split=split,G=g,
                           corrected_target=(n*(row["N_loss"]-g)/kappa**4
                                             +np.pi**2/256*np.log(n)**2))
                rows.append(row)
            write_csv(out/(split+".csv"),rows)
            # Test targets are deliberately not printed or summarized.
            print(dict(split=split,N=n,cases_completed=len(rows)),flush=True)
    checks=[]
    for n in [18,30,46,98,258]:
        for kappa in [-12,-.35,.75,6]:
            row=finite_components(n,kappa)
            ref=mass_basis_reference(n,kappa/n**2,[np.pi*n])
            row["mass_reference_N_loss"]=float(n*(1-ref["F"][0]))
            row["mass_difference"]=abs(row["N_loss"]-row["mass_reference_N_loss"])
            checks.append(row)
    write_csv(out/"independent_mass_checks.csv",checks)
    write_json(out/"completion.json",dict(completed=True,seconds=time.perf_counter()-started))


if __name__=="__main__":
    main()
