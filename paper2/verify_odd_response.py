"""Independent mass-basis Dyson verification of the new fifth-order formula."""
import argparse
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from model import prefix_initial, second_order_energy
from run_stage_a import write_json, write_csv


def formula(n):
    psi, _, _ = prefix_initial(n,n//2+1)
    w = psi**2
    j = np.arange(len(w))
    alpha = second_order_energy(n,j)/n**3
    weight_prime = w/n
    weight_prime[0] = -.5*w[0]
    mean = w@alpha
    var = w@(alpha**2)-mean**2
    c4 = np.pi**2*var
    c5 = np.pi**2*(weight_prime@(alpha**2)-2*mean*(weight_prime@alpha))
    return dict(c4_kappa=float(c4),c5_kappa=float(c5),
                N_c4=float(n*c4),N_c5=float(n*c5),
                weight_derivative_sum=float(weight_prime.sum()))


def mass_dyson(n):
    spin = n/4
    m = np.arange(-spin,spin+1)
    size = len(m)
    diagonal = -2*m*m+n*n/8+n/2
    off = (spin-m[:-1])*(spin+m[:-1]+1)
    h0 = np.diag(diagonal)+np.diag(off,1)+np.diag(off,-1)
    perturb = np.diag(-2*m/n)
    augmented = np.zeros((4*size,4*size))
    for order in range(4):
        sl = slice(order*size,(order+1)*size)
        augmented[sl,sl] = h0
        if order:
            augmented[sl,slice((order-1)*size,order*size)] = perturb
    initial = np.zeros(4*size)
    initial[0] = 1.
    propagated = (expm(-1j*np.pi*augmented)@initial).reshape(4,size)
    u0,u1,u2,u3 = propagated
    c4 = np.vdot(u2,u2).real-abs(u2[0])**2
    c5 = 2*np.real(np.vdot(u2,u3)-np.conj(u2[0])*u3[0])
    return dict(c4_independent=float(c4),c5_independent=float(c5),
                first_order_norm=float(np.linalg.norm(u1)),
                clean_return_error=float(np.linalg.norm(u0-initial[:size])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior results")
    args.output.mkdir(parents=True)
    sources={}
    for name in ["model.py","run_stage_a.py","verify_odd_response.py"]:
        path=Path(__file__).resolve().parent/name
        shutil.copy2(path,args.output/("source_"+name))
        sources[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    ns=[4,6,8,12,20,32,64,128]
    write_json(args.output/"protocol.json",dict(
        date="2026-10-20",N=ns,expansion_variable="kappa=delta*N**2",
        prediction="C5=pi^2 sum_j w'_j(alpha_j-mean_alpha)^2; w'_0=-w_0/2, w'_j=w_j/N for j>=1",
        independent_method="mass-basis augmented matrix exponential, coefficients through order 3",
        relative_tolerance=1e-7,source_sha256=sources))
    write_json(args.output/"predictions_before_dyson.json",[dict(N=n,**formula(n)) for n in ns])
    rows=[]
    started=time.perf_counter()
    for n in ns:
        r=dict(N=n,**formula(n),**mass_dyson(n))
        for order in [4,5]:
            r[f"relative_error_c{order}"]=abs(r[f"c{order}_kappa"]-r[f"c{order}_independent"])/abs(r[f"c{order}_kappa"])
            if r[f"relative_error_c{order}"]>1e-7:
                write_json(args.output/"failure.json",r)
                raise ArithmeticError("Coefficient formula failed independent validation")
        rows.append(r)
        write_csv(args.output/"results.csv",rows)
        print(r,flush=True)
    write_json(args.output/"asymptotic_coefficients.json",[
        dict(N=n,**formula(n)) for n in [256,1024,4096,16384,65536,262144]])
    write_json(args.output/"completion.json",dict(completed=True,seconds=time.perf_counter()-started,
        max_c4_relative_error=max(r["relative_error_c4"] for r in rows),
        max_c5_relative_error=max(r["relative_error_c5"] for r in rows)))


if __name__=="__main__":
    main()
