"""Print the observed discrepancies used in Table 1 from per-case outputs."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def maximum(data, column):
    return max(float(r[column]) for r in data)


def rotor_changes(data):
    """Compare corrected sums on the union of the two Figure 1 grids."""
    original = rows(data / "diagnostic_rotor_cutoffs.csv")
    refinement = rows(data / "response_analysis_figure1_refinement.csv")
    sums = {(float(v["kappa"]), int(v["cutoff"])): float(v["G_corrected"])
            for v in original}
    if len(original) != 324 or len(sums) != 324 or len(refinement) != 321:
        raise ValueError("Unexpected Figure 1 cutoff grid")
    # As in response_analysis.py, keep the original sums at both signs of 16.
    for v in refinement:
        for sign, label in ((1, "positive"), (-1, "negative")):
            kappa = sign * float(v["k"])
            for cutoff in (512, 1024):
                g = float(v[f"G_{label}_{cutoff}"])
                previous = sums.setdefault((kappa, cutoff), g)
                if abs(previous - g) > 1e-9:
                    raise ValueError(f"Inconsistent rotor sums at kappa={kappa}")
    fields = {k for k, _ in sums}
    return [abs(sums[k, 1024] - sums[k, 512]) for k in fields]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "revision/data")
    parser.add_argument("--mass", type=Path, default=ROOT / "paper2/data/c_corrections_v1/independent_mass_checks.csv")
    parser.add_argument("--cartesian", type=Path, default=ROOT / "paper2/audit_2026-10-22/checks/tensor_checks.csv")
    args = parser.parse_args()
    mass = rows(args.mass)
    cartesian = rows(args.cartesian)
    dyson = rows(args.data / "diagnostic_dyson.csv")
    hp = rows(args.data / "diagnostic_high_precision.csv")
    quad = rows(args.data / "diagnostic_quadrature.csv")
    differences = rotor_changes(args.data)
    counts = [len(mass), len(cartesian), len(dyson), len(hp), len(quad), len(differences)]
    if counts != [20, 60, 24, 10, 6, 802]:
        raise ValueError(f"Unexpected case counts {counts}")
    for name, count, error in [
        ("Mass basis", counts[0], maximum(mass, "mass_difference")),
        ("Cartesian spins", counts[1], maximum(cartesian, "error")),
        ("Dyson C4", counts[2], maximum(dyson, "rel_c4")),
        ("Dyson C5", counts[2], maximum(dyson, "rel_c5")),
        ("60-digit rotor comparison", counts[3], maximum(hp, "relative_error")),
        ("Gauss-Legendre discrepancy", counts[4], maximum(quad, "absolute_discrepancy")),
        ("Gauss-Legendre Gram defect (Frobenius)", counts[4], maximum(quad, "transform_orthogonality")),
        ("Corrected rotor cutoff change", counts[5], max(differences)),
    ]:
        print(f"{name:40s} {count:3d} cases    {error:.12g}")


if __name__ == "__main__":
    main()
