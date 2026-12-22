"""Final numerical audit: new N, later revivals, cutoff and high precision."""
import argparse
import hashlib
import shutil
import time
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.linalg import eigh_tridiagonal
from model import JModel
from run_finite_corrections import rayleigh_shifts
from run_stage_a import write_json, write_csv


def rotor(kappa, cutoff, r=1, guard=96):
    k=cutoff+guard; j=np.arange(k,dtype=float); d=j*(j+1)
    off=-.5*kappa*j[1:]/np.sqrt(4*j[1:]**2-1)
    e,v=eigh_tridiagonal(d,off,lapack_driver="stevd")
    shifts=rayleigh_shifts(d,off,v)
    c=v.T@((-1.)**j*np.sqrt(2*(2*j+1)))
    z=np.expm1(-1j*np.pi*r*shifts)
    return float(np.sum(c[:cutoff]**2*abs(z[:cutoff])**2)
                 +r*r*np.pi**2*kappa**4/256*((2*cutoff-1)**-2+(2*cutoff+1)**-2))


def finite(n,kappa,r=1,width=5):
    m=JModel(n,kappa/n**2,int(np.ceil(width*np.sqrt(n)))+1)
    shift=rayleigh_shifts(m.d,m.off,m.v)*n
    c=m.c/np.linalg.norm(m.c)
    z=np.expm1(-1j*np.pi*r*shift)
    delta=c*z
    b=n*float(np.vdot(delta,delta).real)
    capital_m=n*np.dot(c,delta)
    q=b-abs(capital_m)**2/n
    reconstruction=m.v@c
    actual_change=m.v@delta
    q_reconstructed=n*(np.vdot(actual_change,actual_change).real
                         -abs(np.dot(m.psi0,actual_change))**2)
    phase_bound=np.pi*r*np.sqrt(np.sum(c*c*(shift-n*(m.e-m.d))**2))
    eta=(m.state_bound(np.pi*r*n)+m.initial_distance+phase_bound+
         np.linalg.norm(reconstruction-m.psi0))
    return dict(N=n,kappa=kappa,revival=r,width=width,K=m.k,
                N_loss=float(q),B=b,M_real=float(capital_m.real),M_imag=float(capital_m.imag),
                scaled_bound=float(n*(2*np.sqrt(max(0,q/n))*eta+eta*eta)),
                phase_refinement_state_bound=float(phase_bound),
                reconstructed_difference=float(abs(q-q_reconstructed)),
                initial_tail=m.tail)


def high_precision(kappa,k=40,cutoff=24):
    mp.mp.dps=60
    kap=mp.mpf(str(kappa))
    h=mp.matrix(k)
    for j in range(k):
        h[j,j]=j*(j+1)
        if j:
            h[j,j-1]=h[j-1,j]=-kap*j/(2*mp.sqrt(4*j*j-1))
    e,v=mp.eigsy(h)
    a=mp.matrix([(-1)**j*mp.sqrt(2*(2*j+1)) for j in range(k)])
    c=v.T*a
    g=mp.fsum(c[j]**2*4*mp.sin(mp.pi*(e[j]-j*(j+1))/2)**2 for j in range(cutoff))
    # Same finite section in double precision: no tail estimate in this check.
    j=np.arange(k,dtype=float); d=j*(j+1)
    off=-.5*kappa*j[1:]/np.sqrt(4*j[1:]**2-1)
    ee,vv=eigh_tridiagonal(d,off,lapack_driver="stevd")
    ss=rayleigh_shifts(d,off,vv)
    cc=vv.T@((-1.)**j*np.sqrt(2*(2*j+1)))
    gg=np.sum(cc[:cutoff]**2*abs(np.expm1(-1j*np.pi*ss[:cutoff]))**2)
    return dict(kappa=kappa,dimension=k,cutoff=cutoff,digits=mp.mp.dps,
                G_mp=mp.nstr(g,55),G_double=float(gg),
                absolute_error=float(abs(mp.mpf(float(gg))-g)),
                relative_error=float(abs(mp.mpf(float(gg))-g)/g))


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();out=args.output
    if out.exists():raise FileExistsError("Preserve audit")
    out.mkdir(parents=True)
    hashes={}
    for name in ["verify_final.py","model.py","run_finite_corrections.py"]:
        src=Path(__file__).resolve().parent/name
        shutil.copy2(src,out/("source_"+name))
        hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
    write_json(out/"protocol.json",dict(date="2026-10-20",N=[1500,6000,24000,96000],
               kappa=[-5.5,-2.7,-.6,.6,2.7,5.5],revivals=[1,2,3],
               cutoff_widths=[4,5,6],cutoff_N=98304,
               cutoff_kappa=[-12,-.35,.75,16],
               high_precision_kappa=[-.2,.2,-2,2,-8,8],
               note="Frozen validation; no machine-learning refitting",sources=hashes))
    started=time.perf_counter()
    vals=[]
    for r in [1,2,3]:
        for kappa in [-5.5,-2.7,-.6,.6,2.7,5.5]:
            g=rotor(kappa,1024,r)
            for n in [1500,6000,24000,96000]:
                row=finite(n,kappa,r)
                row.update(G=g,relative_error=abs(row["N_loss"]-g)/g)
                vals.append(row)
    write_csv(out/"later_revivals.csv",vals)
    cutoff=[]
    for kappa in [-12,-.35,.75,16]:
        for width in [4,5,6]:
            cutoff.append(finite(98304,kappa,width=width))
    write_csv(out/"cutoff_checks.csv",cutoff)
    print("Finite checks complete",flush=True)
    high=[]
    for kappa in [-.2,.2,-2,2,-8,8]:
        high.append(high_precision(kappa))
        write_csv(out/"high_precision.csv",high)
        print(dict(kappa=kappa,relative_error=high[-1]["relative_error"]),flush=True)
    write_json(out/"completion.json",dict(completed=True,seconds=time.perf_counter()-started))


if __name__=="__main__":
    main()
