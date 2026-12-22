"""Fixed model comparison; select on validation before reading test targets."""
import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.optimize import minimize
from run_stage_a import write_json, write_csv


def read_csv(path):
    with path.open() as f:
        return [{k: float(v) if k!="split" and k!="arithmetic_note" else v
                 for k,v in r.items()} for r in csv.DictReader(f)]


def arrays(rows):
    return (np.array([r["N"] for r in rows]),
            np.array([r["kappa"] for r in rows]),
            np.array([r["G"] for r in rows]),
            np.array([r["N_loss"] for r in rows]))


def metrics(truth, pred, g):
    err=abs(truth-pred)
    return dict(mae=float(np.mean(err)),maximum=float(np.max(err)),
                mean_relative=float(np.mean(err/np.maximum(abs(g),1e-8))),
                max_relative=float(np.max(err/np.maximum(abs(g),1e-8))))


class Network:
    shapes=[(1,16),(16,),(16,16),(16,),(16,2),(2,)]

    def __init__(self,x,y,seed,reg):
        self.mean=y.mean(axis=0)
        self.scale=y.std(axis=0)
        target=(y-self.mean)/self.scale
        self.reg=reg
        rng=np.random.default_rng(seed)
        parts=[rng.normal(0,.4,s) if len(s)==2 else np.zeros(s)
               for s in self.shapes]
        theta=np.concatenate([v.ravel() for v in parts])
        xx=x[:,None]/16.

        def objective(t):
            w1,b1,w2,b2,w3,b3=self.unpack(t)
            h1=np.tanh(xx@w1+b1)
            h2=np.tanh(h1@w2+b2)
            out=h2@w3+b3
            e=out-target
            loss=np.mean(e*e)+reg*np.mean(t*t)
            dz=2*e/e.size
            gw3=h2.T@dz
            gb3=dz.sum(axis=0)
            dh2=(dz@w3.T)*(1-h2*h2)
            gw2=h1.T@dh2
            gb2=dh2.sum(axis=0)
            dh1=(dh2@w2.T)*(1-h1*h1)
            gw1=xx.T@dh1
            gb1=dh1.sum(axis=0)
            grad=np.concatenate([v.ravel() for v in [gw1,gb1,gw2,gb2,gw3,gb3]])
            grad+=2*reg*t/t.size
            return loss,grad

        started=time.perf_counter()
        fit=minimize(objective,theta,jac=True,method="L-BFGS-B",
                     options=dict(maxiter=1500,ftol=1e-14,gtol=1e-8,maxls=40))
        self.theta=fit.x
        self.fit_record=dict(seed=seed,regularization=reg,seconds=time.perf_counter()-started,
                             success=bool(fit.success),message=str(fit.message),
                             iterations=int(fit.nit),objective=float(fit.fun))

    def unpack(self,t):
        out=[]; start=0
        for shape in self.shapes:
            length=int(np.prod(shape))
            out.append(t[start:start+length].reshape(shape))
            start+=length
        return out

    def __call__(self,x):
        w1,b1,w2,b2,w3,b3=self.unpack(self.theta)
        h1=np.tanh(np.asarray(x)[:,None]/16@w1+b1)
        h2=np.tanh(h1@w2+b2)
        return (h2@w3+b3)*self.scale+self.mean


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    if out.exists(): raise FileExistsError("Preserve comparison")
    out.mkdir(parents=True)
    shutil.copy2(__file__,out/"source_learn_corrections.py")
    protocol=json.loads((args.data/"protocol.json").read_text())
    train=read_csv(args.data/"train.csv")
    val=read_csv(args.data/"validation.csv")
    x=np.array(sorted(set(r["kappa"] for r in train)))
    coeff=[]
    for k in x:
        rows=[r for r in train if r["kappa"]==k]
        a=np.array([[np.log(r["N"]),1.] for r in rows])
        y=np.array([r["corrected_target"] for r in rows])
        coeff.append(np.linalg.lstsq(a,y,rcond=None)[0])
    coeff=np.array(coeff)
    write_csv(out/"training_coefficients.csv",
              [dict(kappa=k,b=b,c=c) for k,(b,c) in zip(x,coeff)])
    models={}
    for degree in [3,5,7]:
        p=np.polynomial.polynomial.polyfit(x/16,coeff,degree)
        models["polynomial_"+str(degree)]=lambda k,p=p: np.polynomial.polynomial.polyval(k/16,p).T
    models["cubic_spline"]=CubicSpline(x,coeff)
    rb=RBFInterpolator((x/16)[:,None],coeff,kernel="thin_plate_spline")
    models["rbf"]=lambda k:rb((k/16)[:,None])
    fit_records=[]
    for seed in protocol["neural_model"]["seeds"]:
        for reg in protocol["neural_model"]["regularization"]:
            name=f"mlp_seed{seed}_reg{reg}"
            net=Network(x,coeff,seed,reg)
            models[name]=net
            fit_records.append(dict(model=name,**net.fit_record))
            np.savez_compressed(out/(name+".npz"),theta=net.theta,
                                mean=net.mean,scale=net.scale)
    write_json(out/"neural_fits.json",fit_records)

    def prediction(name,n,k,g):
        if name=="rotor": return g
        leading=-np.pi**2/256*np.log(n)**2
        if name=="leading_log": return g+k**4/n*leading
        bc=models[name](k)
        return g+k**4/n*(leading+bc[:,0]*np.log(n)+bc[:,1])

    n,k,g,y=arrays(val)
    scores=[]
    for name in ["rotor","leading_log"]+list(models):
        scores.append(dict(model=name,**metrics(y,prediction(name,n,k,g),g)))
    best_simple=min([r for r in scores if r["model"] in models and not r["model"].startswith("mlp")],
                    key=lambda r:r["mae"])["model"]
    best_nn=min([r for r in scores if r["model"].startswith("mlp")],
                key=lambda r:r["mae"])["model"]
    write_csv(out/"validation_metrics.csv",scores)
    # This file is durably written before any test target is loaded.
    write_json(out/"selected_before_test.json",
               dict(simple=best_simple,neural=best_nn,
                    criterion="validation MAE in N_loss",
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    results=[]; predictions=[]
    selected=["rotor","leading_log",best_simple,best_nn]
    for split in ["test","test_size_only"]:
        rows=read_csv(args.data/(split+".csv"))
        n,k,g,y=arrays(rows)
        for name in selected:
            pred=prediction(name,n,k,g)
            results.append(dict(split=split,model=name,**metrics(y,pred,g)))
            predictions.extend(dict(split=split,model=name,N=nn,kappa=kk,G=gg,
                                    actual=yy,predicted=pp,error=pp-yy)
                               for nn,kk,gg,yy,pp in zip(n,k,g,y,pred))
    write_csv(out/"test_metrics.csv",results)
    write_csv(out/"test_predictions.csv",predictions)
    write_json(out/"completion.json",dict(completed=True,test_used_for_selection=False))
    print(json.dumps(dict(selected=[best_simple,best_nn],test=results),indent=2))


if __name__=="__main__":
    main()
