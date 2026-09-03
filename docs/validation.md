# Validation

The Python implementation is checked against frozen outputs from the original R
manuscript implementation. These checks are meant to make the port auditable;
they are not required for ordinary use of `meldz` on new spectra.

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

The default `environment.yml` is Python-only and is sufficient for the fast
parity suite:

Run the fast parity suite from the repository root:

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
conda env update -f environment-validation-r.yml
python3 -m pip install -e ".[r]"
```

This installs R, `tmvtnorm`, and `rpy2`. Use it only when explicitly checking
the R-backed eta-moment implementation or regenerating R-dependent validation
material.

## Detailed Notes

For the longer migration note with additional commands and expected numerical
agreement, see `validation/r_parity/python_reproducible_examples.md`.
