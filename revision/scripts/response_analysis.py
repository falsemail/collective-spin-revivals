"""Reproduce the revised Figures 1 and 3 and finite-size checks from archived inputs."""
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INPUTS = DATA / "response_analysis_inputs"
FIGURES = ROOT / "figures"
A = np.pi**2 / 256
MODELS = {"constant": 0, "linear": 1, "fixed quadratic": 1, "free quadratic": 2}


def record_inputs():
    sources = {
        "train.csv": "c_corrections_v1/train.csv",
        "test_size_only.csv": "c_corrections_v1/test_size_only.csv",
        "rotor_curves.csv": "e_curves_v1/rotor_curves.csv",
        "results.csv": "a_bulk_v1/results.csv",
        "rotor_results.csv": "b_rotor_v1/rotor_results.csv",
        "later_revivals.csv": "d_final_v1/later_revivals.csv",
    }
    metadata = {
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "input_sources": {
            name: {"archived_data_path": origin,
                   "sha256": hashlib.sha256((INPUTS / name).read_bytes()).hexdigest()}
            for name, origin in sources.items()
        },
        "fit_sensitivity": "Retrospective fixed-field revision analysis",
        "fit_training_sizes": [384, 768, 3072, 12288],
        "fit_check_size": 98304,
    }
    (DATA / "response_analysis_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")


def read_table(name):
    with (INPUTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def emit(name, rows):
    with (DATA / f"response_analysis_{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rotor_modes(kappa, retained, guard, last_index=None, driver="stebz"):
    """Return the retained eigenvectors and centered Rayleigh shifts."""
    j = np.arange(retained + guard, dtype=float)
    d = j * (j + 1)
    off = -0.5 * kappa * j[1:] / np.sqrt(4 * j[1:]**2 - 1)
    last = retained - 1 if last_index is None else last_index
    if driver == "stemr":
        _, v = eigh_tridiagonal(d, off, lapack_driver=driver)
        v = v[:, :last+1]
    else:
        _, v = eigh_tridiagonal(d, off, select="i", select_range=(0, last),
                                lapack_driver=driver, tol=1e-15)
    shifts = np.sum((d[:, None] - d[None, :last+1]) * v**2, axis=0)
    shifts += 2 * np.sum(off[:, None] * v[1:, :] * v[:-1, :], axis=0)
    return j, v, shifts


def rotor_terms(kappa, retained, guard, last_index=None):
    j, v, shifts = rotor_modes(kappa, retained, guard, last_index)
    weights = (v.T @ ((-1.)**j * np.sqrt(2*(2*j+1))))**2
    return weights, shifts


def quartic_tail(k, retained):
    return A * k**4 * ((2*retained - 1.)**-2 + (2*retained + 1.)**-2)


def small_field():
    rows = []
    for k in (0.01, 0.025, 0.05, 0.10):
        by_sign = {s: rotor_terms(s*k, 128, 32) for s in (-1, 1)}
        for r in (1, 2, 3):
            g = {}
            for s, (w, shift) in by_sign.items():
                g[s] = np.dot(w, 4*np.sin(r*np.pi*shift/2)**2) + r**2*quartic_tail(k, 128)
            asym = (g[1] - g[-1]) / (g[1] + g[-1])
            rows.append(dict(k=k, r=r, G_positive=g[1], G_negative=g[-1],
                             asymmetry=asym, asymmetry_over_k=asym/k,
                             slope_error=asym/k + 2/9))
    emit("asymmetry_small", rows)


def low_modes():
    references = {float(row["kappa"]): float(row["G"])
                  for row in read_table("later_revivals.csv") if int(row["revival"]) == 1}
    rows = []
    for k, g in sorted(references.items()):
        weights, shifts = rotor_terms(k, 1024, 128, last_index=4)
        parts = weights * 4*np.sin(np.pi*shifts/2)**2
        for j in (0, 1, 2, 4):
            rows.append(dict(kappa=k, j_max=j, partial_sum=sum(parts[:j+1]),
                             G_reference=g, fraction=sum(parts[:j+1])/g))
    emit("sectors", rows)


def fit_curve(model, sizes, y):
    x = np.log(sizes)
    p = np.polynomial.polynomial.polyfit(x, y + A*x**2 if model == "fixed quadratic" else y,
                                         MODELS[model])
    return np.array([*p, -A]) if model == "fixed quadratic" else p


def quartic_coefficient(n):
    """Exact finite-N formula C4,1/N^7, evaluated in floating point."""
    ell = n // 2
    j = np.arange(1, ell + 1, dtype=float)
    ratios = (2*j + 1)/(2*j - 1) * (ell - j + 1)/(ell + j + 1)
    with np.errstate(under="ignore"):
        w = np.r_[1., np.cumprod(ratios)]/(ell+1)
    if not np.isclose(w.sum(), 1, rtol=2e-13):
        raise ArithmeticError("CG weights failed normalization")
    j = np.arange(ell + 1, dtype=float)
    alpha = (1 + 4/n + 4*j*(j+1)/n**2)/(8*(2*j-1)*(2*j+3))
    return n*np.pi**2 * np.dot(w, (alpha - np.dot(w, alpha))**2)


def fit_data():
    raw = read_table("train.csv") + read_table("test_size_only.csv")
    fields = sorted({float(v["kappa"]) for v in raw})
    cases = []
    for row in raw:
        n, k = int(row["N"]), float(row["kappa"])
        g, b, q, p = (float(row[key]) for key in ("G", "B", "N_loss", "phase_projection"))
        if abs((b-p)-q) > 1e-11:
            raise ArithmeticError("Spectral decomposition disagrees with reported loss")
        cases.append(dict(kappa=k, N=n, G=g, N_loss=q, B_minus_G=b-g, projection=p,
                          total=q-g, y=n*(q-g)/k**4, y_B=n*(b-g)/k**4))
    emit("signed", cases)
    fit_rows = []
    bench_rows = []
    groups = {k: sorted((v for v in cases if v["kappa"] == k), key=lambda v: v["N"])
              for k in fields}
    for n in (2, 384, 768, 3072, 12288, 98304):
        c4 = quartic_coefficient(n)
        bench_rows.append(dict(N=n, C4_over_N7=c4, Y0=n*(c4 - np.pi**2/128)))
    if not np.isclose(bench_rows[0]["C4_over_N7"]*2**7, 4*np.pi**2):
        raise ArithmeticError("Exact N=2 benchmark failed")
    emit("quartic", bench_rows)
    groups[0.] = [dict(N=v["N"], y=v["Y0"]) for v in bench_rows[1:]]
    for k, group in sorted(groups.items()):
        n = np.array([v["N"] for v in group])
        y = np.array([v["y"] for v in group])
        for skip in (0, 1):
            for model in MODELS:
                p = fit_curve(model, n[skip:-1], y[skip:-1])
                pred = np.polynomial.polynomial.polyval(np.log(n[-1]), p)
                qerr = (pred - y[-1]) * (k**4 if k else 1.)/n[-1]
                fit_rows.append(dict(kappa=k, n_min=n[skip], n_train=len(n)-skip-1,
                                     n_check=n[-1], model=model,
                                     c=p[0], b=p[1] if len(p)>1 else 0.,
                                     log_squared=p[2] if len(p)>2 else 0.,
                                     y_data=y[-1], y_pred=pred,
                                     Q_or_quartic_signed_error=qerr,
                                     error_relative_to_G_or_quartic=abs(qerr)/(group[-1]["G"] if k else np.pi**2/128)))
    emit("fits", fit_rows)
    scores = []
    for kmax in (2, 16):
        for lower in (384, 768):
            for model in MODELS:
                errors = [v["error_relative_to_G_or_quartic"] for v in fit_rows
                          if 0 < abs(v["kappa"]) <= kmax and v["n_min"]==lower and v["model"]==model]
                scores.append(dict(max_abs_k=kmax, min_N=lower, model=model, n_fields=len(errors),
                                   median_rel_error=np.median(errors), max_rel_error=max(errors)))
    emit("fit_scores", scores)
    slopes = []
    for k in fields:
        g = groups[k]
        for count in (2, 3):
            x = [np.log(v["N"]) for v in g[-count:]]
            y = [v["y_B"] for v in g[-count:]]
            c, slope = np.polynomial.polynomial.polyfit(x, y, 1)
            slopes.append(dict(kappa=k, n_points=count, min_N=g[-count]["N"], slope=slope,
                               reference=-A, intercept=c))
    emit("B_slopes", slopes)
    return cases


def crossover():
    bulk = read_table("results.csv")
    rows = []
    for n in sorted({int(r["N"]) for r in bulk}):
        for x in (-1., 1.):
            group = [r for r in bulk if int(r["N"])==n and float(r["x"])==x]
            nominal = next(float(v["F"]) for v in group if float(v["s"])==0.)
            highest = max(group, key=lambda v: float(v["F"]))
            rows.append(dict(N=n, x=x, kappa=x*np.sqrt(n), F_at_nominal=nominal,
                             max_sampled_F=float(highest["F"]), sampled_offset=float(highest["s"])))
    emit("crossover", rows)
    rotor = []
    for row in read_table("rotor_results.csv"):
        k = float(row["kappa"])
        if abs(k) in (32., 64., 128.) and int(row["cutoff"])==2048:
            g = float(row["G_tail_corrected_candidate"])
            rotor.append(dict(kappa=k, G=g, G_over_k2=g/k**2))
    emit("large_k", rotor)


def figure1_pair(k, retained):
    """Corrected G(+k), G(-k) from one eigensystem by field reversal."""
    j, v, shifts = rotor_modes(k, retained, 128, driver="stemr")
    # H(-k) = P H(k) P, P_jj = (-1)^j. Move P onto the source.
    source = np.sqrt(2*(2*j+1))
    weights = (v.T @ np.column_stack(((-1.)**j * source, source)))**2
    return (4*np.sin(np.pi*shifts/2)**2) @ weights + quartic_tail(k, retained)


def figure1_curves():
    """Preserve every archived point and add a uniform mesh from 8 to 16."""
    curves = {float(r["kappa"]):float(r["G_corrected"]) for r in read_table("rotor_curves.csv")
              if int(r["cutoff"])==1024}
    grid = np.linspace(8., 16., 321)
    checks = []
    for k in grid:
        p0, m0 = figure1_pair(k, 512)
        p, m = figure1_pair(k, 1024)
        checks.append(dict(k=k, G_positive_512=p0, G_negative_512=m0,
                           G_positive_1024=p, G_negative_1024=m))
        # The common endpoint k=16 is an independent check on both signs.
        if k in curves and max(abs(curves[k]-p), abs(curves[-k]-m)) > 1e-9:
            raise ArithmeticError("Refinement disagrees with archived endpoint")
        curves.setdefault(k, p)
        curves.setdefault(-k, m)
    emit("figure1_refinement", checks)
    # Compare the two uniform grids. Interpolation here only measures the
    # deviation from straight segments in panel (b)'s log-horizontal scale.
    gp = np.array([curves[k] for k in grid])
    gm = np.array([curves[-k] for k in grid])
    d = (gp-gm)/(gp+gm)
    coarse = np.interp(np.log(grid), np.log(grid[::2]), d[::2])
    print("Figure 1(b) max |D1 - coarse segment|:", max(abs(d-coarse)))
    for step in (2, 1):
        y = d[::step]
        turns = np.flatnonzero(np.diff(np.sign(np.diff(y)))) + 1
        print("Step", step/40, "sampled extrema (k, D1):", list(zip(grid[::step][turns], y[turns])))
    return curves


def figures(cases):
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42, "mathtext.fontset":"dejavusans",
                         "legend.fontsize":8.6, "axes.titlesize":10})
    blue, orange, green = "#216699", "#AD4925", "#28744D"
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.85), layout="constrained")
    curves = figure1_curves()
    k = np.array(sorted(v for v in curves if v>0))
    gp, gm = np.array([curves[v] for v in k]), np.array([curves[-v] for v in k])
    asym = (gp - gm)/(gp + gm)
    emit("figure1", [dict(k=kk, G_positive=p, G_negative=m, D1=a) for kk,p,m,a in zip(k,gp,gm,asym)])
    axes[0].loglog(k, gm/k**4, color=blue, label=r"$\kappa=-k$")
    axes[0].loglog(k, gp/k**4, "--", color=orange, label=r"$\kappa=+k$")
    axes[0].axhline(np.pi**2/128, ls=":", color=".3", label=r"$\pi^2/128$")
    axes[0].set(title="(a) Scaled revival loss", ylabel=r"$G_1(\kappa)/k^4$")
    axes[0].legend(loc="lower left", frameon=False)
    axes[1].semilogx(k, asym, color=blue, label=r"$\mathcal{D}_1(k)$")
    small = k<=0.8
    axes[1].semilogx(k[small], -2*k[small]/9, "--", color=orange, label=r"$-2k/9$")
    axes[1].axhline(0, lw=.7, color=".55")
    axes[1].set(title="(b) Field-reversal asymmetry", ylabel=r"$\mathcal{D}_1(k)$")
    axes[1].legend(loc="lower left", frameon=False)
    for ax in axes:
        ax.set_xlabel(r"$k=|\kappa|$")
        ax.set_xticks([.05,.2,1,4,16], ["0.05","0.2","1","4","16"])
    fig.savefig(FIGURES/"figure1.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.8), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios":[1,1.25]}, layout="constrained")
    for i, kappa in enumerate((-2., 2.)):
        group = sorted((v for v in cases if v["kappa"] == kappa), key=lambda v: v["N"])
        n = np.array([v["N"] for v in group])
        scale = n/kappa**4
        b = np.array([v["B_minus_G"] for v in group])
        projection = np.array([v["projection"] for v in group])
        total = np.array([v["total"] for v in group])
        top, bottom = axes[:,i]
        top.plot(n, scale*b, "-o", color=green, ms=4, label=r"$B_N-G_1$")
        top.axhline(0, lw=.8, color=".55")
        top.set_title(r"("+("a" if i==0 else "b")+r") $\kappa="+f"{kappa:+g}$")
        top.legend(frameon=False, loc="lower left")
        bottom.plot(n, -scale*projection, "--s", ms=4.5, markerfacecolor="white", color=orange,
                    label=r"$-|M_N|^2/N$")
        bottom.plot(n, scale*total, ":^", ms=3.7, color=blue,
                    label=r"$N(1-F_N)-G_1$")
        bottom.legend(frameon=False, loc="lower left")
        bottom.set_xscale("log")
        bottom.set_xticks([384,3072,12288,98304], ["384","3072","12288","98304"])
        bottom.set_xlabel(r"$N$")
        bottom.minorticks_off()
    axes[0,0].set_ylabel(r"$N(B_N-G_1)/\kappa^4$")
    axes[1,0].set_ylabel(r"Signed term $\times N/\kappa^4$")
    plt.setp(axes[1, :], ylim=(-5.1, 0))
    fig.savefig(FIGURES/"figure3.pdf")
    plt.close(fig)


if __name__ == "__main__":
    record_inputs()
    small_field()
    low_modes()
    cases = fit_data()
    crossover()
    figures(cases)
