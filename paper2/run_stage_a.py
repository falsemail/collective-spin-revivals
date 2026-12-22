"""Frozen exploratory tests of the pre-existing large-N detuning conjecture."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import scipy
from model import JModel, continuum_amplitude, mass_basis_reference

ROOT = Path(__file__).resolve().parent


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["verify", "bulk"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory; do not overwrite experiments")
    args.output.mkdir(parents=True)
    source_hashes = {}
    for name in ["model.py", "run_stage_a.py"]:
        source = ROOT/name
        shutil.copy2(source, args.output/("source_"+name))
        source_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    ns = [8, 12, 20, 64, 256, 1024] if args.stage == "verify" else [256, 1024, 4096, 16384, 65536, 262144]
    xs = [-2., -.5, 0., .5, 2.] if args.stage == "verify" else [-2., -1., -.5, -.2, .2, .5, 1., 2.]
    offsets = np.array([-2., -1., 0., .5, 1., 2., 4.])
    write_json(args.output/"protocol.json", dict(
        date="2026-10-20", stage=args.stage, N=ns, x=xs, offsets=offsets.tolist(),
        delta="x/N**1.5", cutoff="min(N/2+1, ceil(5 sqrt(N))+1)",
        maximum_accepted_fidelity_bound=1e-6, sources=source_hashes,
        runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        status="Development test of a historical conjecture; not a blind model-selection test"))
    write_json(args.output/"predictions_before_computation.json", [
        dict(x=x, s=float(s), F=float(abs(continuum_amplitude(x, s))**2))
        for x in xs for s in offsets])
    rows, audits, spectra = [], [], []
    total_start = time.perf_counter()
    for n in ns:
        for x in xs:
            start = time.perf_counter()
            delta = x/n**1.5
            k = min(n//2+1, int(np.ceil(5*np.sqrt(n)))+1)
            model = JModel(n, delta, k)
            times = np.pi*n+offsets
            audit = model.record(float(max(times)))
            audit.update(x=x, seconds=time.perf_counter()-start)
            if audit["fidelity_bound"] > 1e-6:
                write_json(args.output/"failed_bound.json", audit)
                raise ArithmeticError("Truncation/numerical residual estimate exceeds protocol")
            f = model.fidelity(times)
            q = model.conversion(times)
            diag = model.phase_weight_diagnostics(offsets)
            if args.stage == "verify":
                ref = mass_basis_reference(n, delta, times)
                audit.update(mass_F_error=float(np.max(abs(f-ref["F"]))),
                             mass_q_error=float(np.max(abs(q-ref["q"]))),
                             mass_norm_error=float(np.max(abs(ref["norm"]-1))))
                if max(audit["mass_F_error"], audit["mass_q_error"]) > 1e-7:
                    raise ArithmeticError("Independent mass/J basis comparison failed")
            audits.append(audit)
            np.savez_compressed(args.output/("spectrum_N%d_x%+.4g.npz"%(n,x)),
                                J=model.j, e=model.e, clean_e=model.d,
                                perturbed_weights=model.c**2, clean_weights=model.psi0**2)
            for i, s in enumerate(offsets):
                pred = float(abs(continuum_amplitude(x, s))**2)
                row = dict(N=n, x=x, delta=delta, s=float(s), F=float(f[i]),
                           q=float(q[i]), prediction=pred, abs_error=abs(float(f[i])-pred),
                           K=k, fidelity_bound=audit["fidelity_bound"])
                row.update({key: float(value[i]) for key,value in diag.items()})
                rows.append(row)
            write_csv(args.output/"results.csv", rows)
            write_json(args.output/"audits.json", audits)
        print(json.dumps(dict(N=n, completed=len(audits),
                              max_prediction_error=max(r["abs_error"] for r in rows if r["N"]==n),
                              max_bound=max(r["fidelity_bound"] for r in rows if r["N"]==n))), flush=True)
    write_json(args.output/"completion.json", dict(
        completed=True, seconds=time.perf_counter()-total_start, cases=len(audits),
        points=len(rows), max_prediction_error=max(r["abs_error"] for r in rows),
        max_fidelity_bound=max(r["fidelity_bound"] for r in rows)))


if __name__ == "__main__":
    main()
