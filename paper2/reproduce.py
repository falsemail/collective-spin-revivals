"""Numerical smoke reproduction in a new directory; no stored data overwritten."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from model import mass_basis_reference
from run_finite_corrections import finite_components, rotor_spectral
from verify_odd_response import formula,mass_dyson

p=argparse.ArgumentParser()
p.add_argument("--output",type=Path,required=True)
p.add_argument("--full",action="store_true")
args=p.parse_args()
out=args.output.resolve()
if out.exists():raise FileExistsError("Use a fresh output directory")
out.mkdir(parents=True)
root=Path(__file__).resolve().parent
rows=[]
for n in [10,30,50]:
    a=formula(n);b=mass_dyson(n)
    for order in [4,5]:
        relative=abs(a[f"c{order}_kappa"]-b[f"c{order}_independent"])/abs(a[f"c{order}_kappa"])
        rows.append(dict(check="Dyson",N=n,order=order,error=relative,tolerance=1e-8))
for n in [74,202,514]:
    for kappa in [-1.3,.9]:
        a=finite_components(n,kappa)
        b=mass_basis_reference(n,kappa/n**2,[np.pi*n])
        error=abs(a["N_loss"]-n*(1-b["F"][0]))
        rows.append(dict(check="mass_basis",N=n,kappa=kappa,error=float(error),tolerance=2e-8))
for kappa in [-.9,.9]:
    a=rotor_spectral(kappa,128)["G_corrected"]
    b=rotor_spectral(kappa,256)["G_corrected"]
    rows.append(dict(check="rotor_cutoff",kappa=kappa,error=abs(a-b),tolerance=1e-8))
passed=all(r["error"]<r["tolerance"] for r in rows)
(out/"quick_results.json").write_text(json.dumps(dict(passed=passed,checks=rows),indent=2)+"\n")
if not passed:raise ArithmeticError("Smoke reproduction failed; inspect results")
if args.full:
    commands=[
        ["verify_odd_response.py","--output",str(out/"odd")],
        ["run_finite_corrections.py","--output",str(out/"corrections")],
        ["learn_corrections.py","--data",str(out/"corrections"),"--output",str(out/"learning")],
        ["verify_final.py","--output",str(out/"audit")]]
    for command in commands:
        with (out/(command[0]+".log")).open("w") as log:
            subprocess.run([sys.executable,str(root/command[0]),*command[1:]],
                           cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
(out/"completion.json").write_text(json.dumps(dict(completed=True,full=args.full))+"\n")
print(json.dumps(dict(passed=passed,checks=len(rows),full=args.full,output=str(out)),indent=2))
