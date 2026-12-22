"""Additional rotor sampling for presentation, with a cutoff refinement."""
from pathlib import Path
import shutil
import numpy as np
from run_finite_corrections import rotor_spectral
from run_stage_a import write_json,write_csv

out=Path(__file__).resolve().parent/"data/e_curves_v1"
if out.exists():raise FileExistsError("Preserve plotted data")
out.mkdir()
shutil.copy2(__file__,out/"source_run_figure_data.py")
grid=np.geomspace(.05,16,81)
write_json(out/"protocol.json",dict(purpose="Plot sampling, not held-out prediction",
                                  magnitudes=grid.tolist(),signs=[-1,1],
                                  cutoffs=[512,1024],guard=128))
rows=[]
for k in grid:
    for sign in [-1,1]:
        for cutoff in [512,1024]:
            rows.append(dict(kappa=float(sign*k),**rotor_spectral(sign*k,cutoff)))
write_csv(out/"rotor_curves.csv",rows)
write_json(out/"completion.json",dict(completed=True,cases=len(rows)))
