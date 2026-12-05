# R parity validation

This directory contains the historical checks used to compare the Python
implementation with frozen outputs from the original R manuscript code.
It is intended for development and auditing, rather than ordinary MELDz use.
The fixtures describe the historical model settings; they do not define the
current package defaults. Current regression tests live in the repository's
`tests/` directory.

- `fixtures/`: three-spectrum reference data and exported R calculations.
- `tests/`: fast and slow parity checks.
- `scripts/`: historical fitting, plotting, input preparation, and benchmark helpers.
- `raw_jwst_dat/`: inputs for the historical prepared-data example.

The commands below run from the repository root. The prepared-data command-line
example uses `fit_composite_linedet` explicitly to retain its historical
three-model interpretation; the current four-model workflow is in the
[batch walkthrough](../../examples/jwst_meldz_example.ipynb).

## Fixtures

The three validation spectra live under:

```text
validation/r_parity/fixtures/spec_00004
validation/r_parity/fixtures/spec_00033
validation/r_parity/fixtures/spec_02263
```

Each fixture contains the spectrum data, model hyperparameters, exported grids,
selected intermediate quantities, and R reference outputs.

The frozen R estimates of the additional variance are retained for provenance,
but are not parity targets. The original diagonal-covariance shortcut weighted
the response by the inverse variance twice when profiling the alternative
model. Current `sigma2` regression tests instead use the corrected generalized
least-squares calculation.

## Fast Parity Suite

Run the fast parity suite from the repository root using `environment.yml`:

```bash
python3 validation/r_parity/tests/parity.py
```

This checks structural model pieces, selected likelihood/evidence values,
posterior summaries, plotting helpers, package exports, and experiment smoke
interfaces.

## Full-Grid Agreement Check

For the closest reproduction of the R examples, run:

```bash
python3 validation/r_parity/scripts/run_reproducible_examples.py \
  --spectra spec_00004 spec_00033 spec_02263 \
  --grid full \
  --n-jobs 8 \
  --eta-moment-backend truncnorm-package \
  --output outputs/python_full_grid_all_examples.csv \
  --posterior-output outputs/python_full_grid_all_examples_posterior.csv \
  --agreement-output outputs/python_full_grid_agreement_report.csv
```

The agreement report compares Python and R outputs side by side, including log
Bayes factors, posterior summaries, fitted parameters, and grid-level
diagnostics.

## Optional R Backend

R is not required for standard MELDz runs or the fast parity checks. The
optional `rpy2-tmvtnorm` backend is available for validation and development:

```bash
conda env update -f validation/r_parity/environment-validation-r.yml
python3 -m pip install -e ".[r]"
```

This installs R, `tmvtnorm`, and `rpy2`. Use it only when explicitly checking
the R-backed eta-moment implementation or regenerating R-dependent validation
material.

## Detailed Notes

For the longer migration note with additional commands and expected numerical
agreement, see [the historical agreement notes](python_reproducible_examples.md).
