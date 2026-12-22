"""Independent quadrature/DVR check and convergence study of rotor point source."""
import argparse
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre, eval_legendre
from run_crossover import rotor_loss
from run_stage_a import write_json, write_csv


def quadrature_rotor(kappa, dimension):
    x,w=roots_legendre(dimension)
    j=np.arange(dimension)
    transform=np.sqrt(w[:,None]*(2*j+1)/2)*eval_legendre(j[None,:],x[:,None])
    kinetic=(transform*(j*(j+1)))@transform.T
    h=kinetic-np.diag(kappa*x/2)
    e,v=eigh(h,driver="evd")
    # Endpoint-source coefficients from normalized Legendre polynomial values.
    source=np.sqrt(4*(2*j+1))*eval_legendre(j,-1.)/np.sqrt(2.)
    source_grid=transform@source
    c=v.T@source_grid
    shifts=e-j*(j+1)
    return dict(G=float(np.dot(c*c,4*np.sin(np.pi*shifts/2)**2)),
                transform_orthogonality=float(np.linalg.norm(transform.T@transform-np.eye(dimension))),
                max_eigenvalue=e[-1].item())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    out=args.output
    if out.exists():
        raise FileExistsError("Preserve completed experiments")
    out.mkdir(parents=True)
    sources={}
    for name in ["model.py","run_stage_a.py","run_crossover.py","verify_rotor.py"]:
        path=Path(__file__).resolve().parent/name
        shutil.copy2(path,out/("source_"+name))
        sources[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    small=[-.3,-.2,-.1,-.05,.05,.1,.2,.3]
    extended=[-128.,-64.,-32.,-7.5,-1.7,1.7,7.5,32.,64.,128.]
    write_json(out/"protocol.json",dict(
        date="2026-10-20",small_kappa=small,extended_kappa=extended,
        cutoffs=[512,1024,2048],guard=128,
        independent_DVR=dict(dimension=128,kappa=[-8.,-2.,-.2,.2,2.,8.]),
        small_kappa_prediction="pi^2*kappa^4/128 - pi^2*kappa^5/576",
        tail_correction_candidate="pi^2*kappa^4/(512*K^2)",
        large_kappa_ratio_candidate=float(np.pi**2/16),
        caveat="Tail correction is an asymptotic candidate, not a certified error bound",
        sources=sources))
    write_json(out/"predictions_before_computation.json",[
        dict(kappa=k,prediction=float(np.pi**2*k**4/128-np.pi**2*k**5/576))
        for k in small])
    started=time.perf_counter()
    independent=[]
    for kappa in [-8.,-2.,-.2,.2,2.,8.]:
        ref=rotor_loss(kappa,128,guard=0)
        dvr=quadrature_rotor(kappa,128)
        row=dict(kappa=kappa,J_basis_G=ref["G_full"],**dvr)
        row["absolute_difference"]=abs(row["G"]-row["J_basis_G"])
        independent.append(row)
        if row["absolute_difference"]>1e-5:
            write_json(out/"DVR_failure.json",row)
            raise ArithmeticError("Independent rotor quadrature disagreement")
    write_json(out/"independent_DVR.json",independent)
    rows=[]
    for kappa in small+extended:
        cuts=[512] if kappa in small else [512,1024,2048]
        for cutoff in cuts:
            r=dict(kappa=kappa,**rotor_loss(kappa,cutoff,guard=128))
            correction=np.pi**2*kappa**4/(512*cutoff**2)
            r.update(tail_correction_candidate=float(correction),
                     G_tail_corrected_candidate=float(r["G_interior"]+correction),
                     small_kappa_prediction=float(np.pi**2*kappa**4/128-np.pi**2*kappa**5/576),
                     G_over_kappa2=float(r["G_interior"]/kappa**2))
            rows.append(r)
        write_csv(out/"rotor_results.csv",rows)
        print(dict(kappa=kappa,G=rows[-1]["G_interior"],ratio=rows[-1]["G_over_kappa2"]),flush=True)
    write_json(out/"completion.json",dict(completed=True,seconds=time.perf_counter()-started,
        cases=len(rows),max_DVR_error=max(r["absolute_difference"] for r in independent)))


if __name__=="__main__":
    main()
