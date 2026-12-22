# Reproducing the collective-spin revival results

**Version 1.2.1. Simiao Fei and Lin Huo, 2026.** This numerical release accompanies *A quantum-rotor scaling limit for the loss of collective-spin revivals*. The scripts evaluate the spin and rotor problems, generate Figures 1–3, and reproduce the numerical comparisons in Table 1 and Supplementary Tables S1–S10. The main manuscript and supplement are supplied separately.

Version 1.2.1 labels Figure 2(b) “First three revivals” and computes the cutoff change in Section S3 from the same 802 signed fields as Table 1. It retains all numerical results from version 1.2.0.

Version 1.2.0 refines the field grid in Figure 1 and extends the Table 1 cutoff comparison to all 802 signed fields. It also adds the convergent coefficient sums of Appendix A.7, Tables S8–S10, the measurement and crossover checks, and a comparison between two numerical environments. The field-reversal asymmetry is denoted by $\mathcal{D}_1$ in Figure 1 and Table S7. Its CSV columns are `D1` and `D1_normalized`, respectively.

## Integrity and environments

Extract the ZIP into a new directory and run the commands below from its root. The recorded figures, generated table fragments and numerical outputs are included. Run the plotting and analysis commands in a second extraction when you want to preserve the first extraction for comparison. Figure and table generators write to their default locations.

Check the release files before running any scripts.

```sh
shasum -a 256 -c SHA256SUMS
```

On Linux, `sha256sum -c SHA256SUMS` performs the same check. The SHA-256 manifest covers the delivered files. The historical `reproduction_check.json` describes release 1.0.0, including the original 81-row Figure 1 data file and its image digest. Release 1.1.0 introduced the large-field study for Tables S6 and S7. Allow for differences in wall time, PDF metadata and BLAS/LAPACK roundoff when comparing a new run with the delivered files.

The calculations were carried out in separate batches on Apple silicon. The following environments reproduce the recorded software versions.

| Environment | Python | Packages | Calculations |
| --- | --- | --- | --- |
| `.calc` | 3.12.10 | NumPy 2.5.3, SciPy 1.18.1, mpmath 1.3.0, Matplotlib 3.11.2 | Diagnostics, Figure 2, platform estimate and second run of the shared points |
| `.fig13` | 3.8.6 | NumPy 1.24.4, SciPy 1.10.1, Matplotlib 3.7.5 | Figures 1 and 3, including the refined grid and the finite-size fits |
| `.large` | 3.9.6 | NumPy 2.0.2, SciPy 1.13.1 | Large-field scan, Tables S8–S10 and first run of the shared points |

```sh
python3.12 -m venv .calc
.calc/bin/python -m pip install -r requirements-calc.txt
python3.8 -m venv .fig13
.fig13/bin/python -m pip install -r requirements-figures13.txt
python3.9 -m venv .large
.large/bin/python -m pip install -r requirements-large-field.txt
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
```

## Recompute the revised figures and tables

```sh
mkdir -p verify
.calc/bin/python paper2/reproduce.py --output verify/smoke
.calc/bin/python revision/scripts/diagnostics.py
.fig13/bin/python revision/scripts/response_analysis.py
.calc/bin/python revision/scripts/diagnostic_render.py
.calc/bin/python revision/scripts/platform_estimate.py
.large/bin/python revision/scripts/large_k_asymptote.py
.large/bin/python revision/scripts/r2_checks.py
.large/bin/python revision/scripts/coefficients.py
.calc/bin/python revision/scripts/r2_checks.py --shared
.calc/bin/python summarize_table1.py
```

To inspect Table 1 from the supplied CSVs alone, run `python3 summarize_table1.py` with the Python standard library. To repeat only the new checks in Tables S8–S10 and the cross-environment comparison, run the two `r2_checks.py` commands in the order shown. The first writes nine CSVs including the reference points. The second reads those reference points and writes the tenth CSV.

The small smoke test creates `verify/smoke/quick_results.json` with 14 checks. It compares the analytic response coefficients with Dyson propagation, the finite-spin return with the independent mass-basis calculation, and corrected rotor sums at two cutoffs. The `--output` path for this and the baseline drivers must be new each time. The plotting commands regenerate `revision/figures/figure1.pdf`, `figure2.pdf` and `figure3.pdf`.

| Manuscript result | Reproduction path and quantities |
| --- | --- |
| Figure 1 and normalized field-reversal asymmetry | `response_analysis.py` reads the 1024-mode corrected rotor sums in `revision/data/response_analysis_inputs/rotor_curves.csv`. It computes the additional samples in `response_analysis_figure1_refinement.csv` and combines the two grids in `response_analysis_figure1.csv`. The separate centered-Rayleigh calculation at small fields is in `response_analysis_asymmetry_small.csv`. |
| Figure 2 and Supplementary Table S1 | `diagnostics.py` solves 5 sizes × 6 signed fields × 3 revivals. For each field and revival, `rotor` in `paper2/verify_final.py` computes the reference $G_r$ using a matrix of dimension 1120 (1024 retained modes and 96 guard modes). It adds the fourth-order tail $T_{4,r}(1024)$ to the sum over the retained modes. `diagnostic_figure2.csv` contains the loss, rotor reference, residual, spectral-norm Gram defect, phase-refinement distance, state diagnostic eta and resulting scaled-loss bound for every case. `diagnostic_render.py` takes the largest value of each diagnostic over the 6 fields separately for each size and revival. |
| Figure 3 and finite-size phase | `response_analysis.py` reads `train.csv` and `test_size_only.csv` and writes `response_analysis_signed.csv`. It preserves the signs of the two corrections. The input columns `M_real`, `M_imag`, `B` and `phase_projection` give the raw phase sum and its squared projection. The plot takes the two signed fields of magnitude 2 from the 70 size/field cases. `response_analysis_B_slopes.csv` gives the slopes at the largest sizes. |
| Appendix A.7 and Section S4 | `coefficients.py` computes the normalized coefficients at r = 1 and kappa = ±2 from rotor eigenpairs and derivatives. In coefficients.csv, compare the cubic intercepts at matrix dimensions 1088 and 2176 and the reduced cutoff window. The finite-spin data enter only the comparisons in coefficients_residuals.csv. The calculation uses the large-field environment. |
| Table 1 | `summarize_table1.py` prints all maxima. Inputs are the archived full mass-basis and Cartesian-spin comparisons plus the regenerated Dyson, high-precision, Gauss–Legendre and rotor-cutoff sweeps. The fresh-output options are illustrated below. |
| Supplementary Tables S2 and S3 | `diagnostic_cutoff.csv` contains all three retained widths at four fields. `diagnostic_rotor_cutoffs.csv` contains the corrected and uncorrected rotor sums and the quartic tail. `diagnostic_high_precision.csv` contains the 60-digit comparisons. `diagnostic_render.py` writes the table rows and diagnostic macros to `revision/manuscript/diagnostic_*.tex`. |
| Supplementary Tables S4 and S5 | `response_analysis_fit_scores.csv` gives the median and maximum extrapolation errors. Select `max_abs_k=16` for S4. The three- and four-size fits at each field are in `response_analysis_fits.csv`. S5 uses `model=fixed quadratic` at signed fields −0.25, 0 and +0.25. The exact zero-field inputs are in `response_analysis_quartic.csv`. |
| Supplementary Tables S6 and S7 | `large_k_asymptote.py` computes the normalized rotor sums in `large_k_extended.csv` and the signed-field comparison in `asymmetry_scan.csv`. For S6 read `G_over_r_kappa2` by field sign and revival index. For S7 read `G1_minus_k`, `G1_plus_k` and `D1_normalized` at the listed field magnitudes. The finer grid near the minimum of the asymmetry is in `response_analysis_figure1.csv`. |
| Section 7, mode fractions and crossover | `large_k_profile.csv` records the fraction of the corrected rotor sum through mode `J = floor(x * abs(kappa))`, inclusive, at both signs of 512. For the crossover at N = 262144, compare the row for kappa = +512 and r = 1 in `large_k_extended.csv` (divide `G` by N) with one minus `F_at_nominal` at x = +1 in `response_analysis_crossover.csv`. |
| Physical interpretation | `response_analysis_sectors.csv` contains partial rotor sums by maximum angular momentum. `response_analysis_large_k.csv` reports the large-field rotor scan. `response_analysis_crossover.csv` gives both the nominal revival and the maximum across the sampled time offsets. `platform_estimate.py` computes the finite-spin example at N=100 and records its assumed interaction rate, time, loss and ideal trial count in `platform_estimate.json`. |

The CSVs in these tables are under `revision/data/`. The revision programs are under `revision/scripts/`, and `summarize_table1.py` is in the release root. The six original input tables are copied byte for byte into `revision/data/response_analysis_inputs/`. Their archive source paths and digests are in `revision/data/response_analysis_protocol.json`, with paths interpreted relative to `paper2/data/`. The diagnostic protocol records parameters and hashes of the seven baseline kernels it imports.

## Figure 1 sampling and Table 1 cutoff comparison

Both panels use the same 401 magnitudes. The original grid has 81 magnitudes. The refinement samples 321 magnitudes from 8 through 16 at spacing 0.025. The two grids share only the endpoint 16. For each new magnitude, `response_analysis.py` uses parity to evaluate both signs from one eigensystem at each cutoff. It adds 128 guard modes and the fourth-order tail to calculations with 512 and 1024 retained modes. The script prints the sampled extrema for spacings 0.05 and 0.025 and compares the finer samples with straight segments on the logarithmic horizontal axis of panel (b).

For Table 1 and Section S3, `summarize_table1.py` and `diagnostic_render.py` share the same grid merger. Run `response_analysis.py` before `diagnostic_render.py` when regenerating the CSVs. The merger combines `diagnostic_rotor_cutoffs.csv` (162 signed fields) and `response_analysis_figure1_refinement.csv` (642 signed fields). It checks the repeated values at both signs of 16, retaining the original pair as in Figure 1. The largest absolute change between the corrected 512- and 1024-mode sums across the 802 distinct signed fields is 5.34328 × 10⁻¹².

## Additional calculations in version 1.2.0

The following files in `revision/data/` are generated by `revision/scripts/r2_checks.py`. All checks use double precision.

| Result | Files and interpretation |
| --- | --- |
| Table S8 and Section 6 | `revision/data/r2_field_errors.csv` gives the observed scaled loss `N_loss` and the bare, leading and fitted predictions (`G1`, `leading`, `fitted`) at N = 98304 for all 14 signed fields. A positive `leading_gain_percent` means that the leading correction reduced the error. `revision/data/r2_error_summary.csv` gives one row per method. |
| Table S9 | `r2_B_slopes.csv` gives the two-point slope of N(B_N − G_r)/κ⁴ against log N for N = 12288 and 98304. For κ = ±1, ±2, ±4 and r = 1, 2, 3, each of the 18 cases has two rows. Spin widths 5 and 6 retain ceil(width × √N) modes, paired with 1536 and 2048 retained rotor modes, respectively. The matrices include 64 additional spin modes and 128 additional rotor modes. The reference slope is −r²π²/256. |
| Table S10 | `r2_free_weights.csv` compares R = G_r/(rκ²) from Table S6 with `R_free`, obtained by replacing only the spectral weights with 4j + 2. It records both terms in R − π²/16 = (R − R_free) + (R_free − π²/16). For each magnitude, take the maximum of `relative_change` over both signs and all three revivals, then multiply by 100 for a percentage. |
| Table S6 cutoff sensitivity | `r2_cutoff.csv` compares R at matrix dimensions 3000 and 4500 for κ = −32 and −128 at r = 2. |
| Figure 2 minima | `r2_figure2_minima.csv` locates the minima of N(1 − F) and 1 − F separately. The `scaled_bound` column applies to N(1 − F) in both rows. |
| Crossover | `r2_bessel.csv` compares the Bessel approximation with the nominal-time spin loss in `response_analysis_crossover.csv` for N = 262144, μ = ±1 and r = 1. |
| Measurement example | `r2_experiment.csv` varies gT by ±0.05% around 100π at fixed δ = −0.00027 for N = 100. Two zero-field rows use balanced systems with actual N = 98 and 102, fixed g and the same nominal gT = 100π. |
| Environment comparison | `r2_shared.csv` records R for κ = ±32, r = 1 and K = 3000 using `.large`. The `--shared` run in `.calc` writes `r2_shared_comparison.csv` with both sets of software versions, values and absolute differences. The two recorded differences are below 5 × 10⁻¹³. |

For Table S8, average the 14 entries in each of `abs_bare`, `abs_leading` and `abs_fitted` to obtain the mean absolute errors in the original units of $Q_N=N(1-F_N)$. The summary column `mean_abs` gives 0.2613, 0.2563 and 0.00132, respectively, after rounding. The endpoint shares in `endpoint_fraction_of_total_abs` also use these unnormalized errors. For the normalized median, first divide each absolute error by the same field's G₁ (columns beginning with `abs_over_G1_`), then take the median across the 14 fields. The summary column `median_abs_over_G1` gives 7.07 × 10⁻⁴, 1.85 × 10⁻⁴ and 7.30 × 10⁻⁷ in the same order.

The fitted prediction fixes the quadratic coefficient at −π²/256 in N[ N(1 − F) − G₁ ]/κ⁴ as a function of log N. The script estimates the linear and constant terms separately for each signed field from N = 384, 768, 3072 and 12288. The test changes only the size. The model comparison was chosen after the data were available.

## Large-field cutoff check

For the large-field script, K is the full matrix dimension. It retains the first K/2 modes in the sum and adds the fourth-order tail. The production scan uses K = 3000 through |kappa| = 256 and K = 6000 for 512 and 1024. The fractional contribution through mode J is `terms[:J+1].sum() / (terms.sum() + tail)`. To repeat the independent K = 4000 versus K = 8000 comparison, run the following from the release root with the large-field environment. The largest absolute change in the normalized sum was below 3e-6.

```sh
PYTHONPATH=revision/scripts .large/bin/python - <<'PY'
from large_k_asymptote import spectrum, G_terms

largest = 0.0
for kappa in (-1024.0, -512.0, 512.0, 1024.0):
    values = {}
    for K in (4000, 8000):
        spec = spectrum(kappa, K)
        for r in (1, 2, 3):
            terms, tail = G_terms(kappa, r, *spec)
            values[K, r] = (terms.sum() + tail) / (r * kappa**2)
    for r in (1, 2, 3):
        change = abs(values[8000, r] - values[4000, r])
        largest = max(largest, change)
        print(kappa, r, change)
print("Largest absolute change", largest)
PY
```

## Recompute the underlying input tables

These commands redo the source calculations, including the two independent spin comparisons in Table 1. The bulk sweep writes 48 spectral snapshots together with its time scans. The corrected rotor and finite-spin data include the signed fields and all original split labels. “Train” and “test” in their filenames identify the historical protocol. The fits comparing four possible size dependences in the revised analysis were specified after those data were available.

```sh
.calc/bin/python paper2/run_finite_corrections.py --output verify/corrections
.calc/bin/python paper2/audit_2026-10-22/verify_revision.py --output verify/cartesian
.calc/bin/python paper2/run_stage_a.py bulk --output verify/bulk
.calc/bin/python paper2/verify_rotor.py --output verify/rotor
.calc/bin/python paper2/verify_final.py --output verify/final
.calc/bin/python paper2/verify_odd_response.py --output verify/odd
.calc/bin/python summarize_table1.py --mass verify/corrections/independent_mass_checks.csv --cartesian verify/cartesian/tensor_checks.csv
```

The original Figure 1 sampling script creates its output relative to its source. To leave the archived rotor data available for comparison, give it a fresh kernel directory.

```sh
mkdir -p verify/curves_kernels/data
cp paper2/*.py verify/curves_kernels/
.calc/bin/python verify/curves_kernels/run_figure_data.py
```

| Fresh output | Archived counterpart under `paper2/data/` |
| --- | --- |
| `verify/corrections/train.csv`, `test_size_only.csv`, `independent_mass_checks.csv` | `c_corrections_v1/` |
| `verify/bulk/results.csv` and spectral snapshots | `a_bulk_v1/` |
| `verify/rotor/rotor_results.csv` | `b_rotor_v1/` |
| `verify/final/later_revivals.csv` | `d_final_v1/` |
| `verify/curves_kernels/data/e_curves_v1/rotor_curves.csv` | `e_curves_v1/` |
| `verify/odd/results.csv` | `a_odd_response_v1/` |

The independent Cartesian results are under `paper2/audit_2026-10-22/checks/`. The original protocols, raw CSVs and scientific source snapshots are retained under `paper2/data/`.

The earlier interpolation experiment is archived in `paper2/data/c_learning_v1/` for provenance. Neither its predictions nor its `test_metrics.csv` enter the fixed-field size extrapolations in Tables S4 and S8. To regenerate only the historical interpolation metrics, run the following command.

```sh
.calc/bin/python paper2/learn_corrections.py --data verify/corrections --output verify/old_interpolation
```

## Licensing and attribution

Copyright © 2026 Simiao Fei and Lin Huo. The Python source, source snapshots and accompanying software documentation are available under the MIT License, including the large-field script. Include the copyright and permission notice with copies or substantial portions of the software. The full notice is in [LICENSES/MIT.txt](LICENSES/MIT.txt).

The authors' numerical data and derived data products, including input and output tables (including the three large-field CSVs), spectra, numerical protocols, figure PDFs and generated table fragments, are available under Creative Commons Attribution 4.0 International. Credit Simiao Fei and Lin Huo, name the release, link the source record and license, and indicate changes. When citing this version, include the [GitHub release URL for v1.2.1](https://github.com/falsemail/collective-spin-revivals/releases/tag/v1.2.1). The license text is included in [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt). [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

Suggested attribution

Simiao Fei and Lin Huo (2026), *A quantum-rotor scaling limit for the loss of collective-spin revivals — numerical reproducibility package*, version 1.2.1. Third-party dependencies are installed separately under their respective licenses.
