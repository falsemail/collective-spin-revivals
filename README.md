# Collective-spin revivals

**Simiao Fei and Lin Huo** · Numerical code and data for *A quantum-rotor scaling limit for the loss of collective-spin revivals*.

[Release v1.2.1](https://github.com/falsemail/collective-spin-revivals/releases/tag/v1.2.1) · [Download the reproducibility package](https://github.com/falsemail/collective-spin-revivals/releases/download/v1.2.1/reproducibility.zip) · [Full reproduction instructions](README_reproduce.md)

The package contains the Python calculations, input grids, numerical outputs and figures used in figures 1–3, table 1 and supplementary tables S1–S10. Version 1.2.1 clarifies the title of figure 2(b) and uses the same 802 signed fields for the cutoff comparison in table 1 and section S3. All numerical results are unchanged from [v1.2.0](https://github.com/falsemail/collective-spin-revivals/releases/tag/v1.2.0).

## Quick check

Download `reproducibility.zip` from the release and extract it into a new directory. The file contains `SHA256SUMS` for the 189 payload files. To check the files and print the numerical summary for table 1, run the following commands in the extracted directory.

```sh
shasum -a 256 -c SHA256SUMS
python3 summarize_table1.py
```

On Linux, `sha256sum -c SHA256SUMS` also works. The table summary requires only the Python standard library. The full calculations use three Python environments described in [README_reproduce.md](README_reproduce.md).

| Result | Main programs |
| --- | --- |
| Finite-spin and rotor calculations | `paper2/model.py`, `paper2/verify_final.py` |
| Figures 1 and 3, finite-size fits | `revision/scripts/response_analysis.py` |
| Figure 2 and truncation checks | `revision/scripts/diagnostics.py`, `revision/scripts/diagnostic_render.py` |
| Large fields and tests by field | `revision/scripts/large_k_asymptote.py`, `revision/scripts/r2_checks.py` |
| Appendix A.7 | `revision/scripts/coefficients.py` |

## Citation and reuse

S. Fei and L. Huo (2026), *Code and data for “A quantum-rotor scaling limit for the loss of collective-spin revivals”*, [version 1.2.1](https://github.com/falsemail/collective-spin-revivals/releases/tag/v1.2.1), GitHub.

The [earlier Zenodo release](https://doi.org/10.5281/zenodo.25157220) covers version 1.1.0. Use the versioned GitHub link above for this release.

The code and software documentation use the [MIT License](LICENSES/MIT.txt). The authors’ numerical data, tables and figures use [CC BY 4.0](LICENSES/CC-BY-4.0.txt).
