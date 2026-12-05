# Python Reproducible Examples

This is a detailed validation note. For the shorter public-facing validation
guide, see [this directory's README](README.md).

This note describes how to verify that the Python implementation reproduces the
R reproducible examples from `alexkuhn0115/Bayesian-emission-line-detection-public`.
It assumes the R fixtures have already been generated under
`validation/r_parity/fixtures`.

## Environment

The default environment is recorded in `environment.yml`. It includes the
Python scientific stack needed for standard MELDz runs and fast parity checks.

Create or refresh the environment with your preferred Conda workflow, for
example:

```bash
conda env update -f environment.yml
```

The optional R-backed eta-moment backend and R-dependent validation tooling live
in `validation/r_parity/environment-validation-r.yml`:

```bash
conda env update -f validation/r_parity/environment-validation-r.yml
python3 -m pip install -e ".[r]"
```

The current Python runner manages BLAS/OpenMP threading for parallel grid runs:
when `--n-jobs > 1`, `--blas-threads` defaults to `1`. This prevents each worker
process from also trying to use all BLAS threads.

## Python API

The package exposes the stable model entry points directly from `meldz`, rather
than requiring users to import from internal modules:

```python
import meldz

result = meldz.fit(
    y,
    hyperparams,
    zeta_grid=zeta_grid,
    delta_grid=delta_grid,
    zeta_resolution=0.001,
)
```

This is the intended public API. The lower-level `fit_linedet_grid` function is
also exported for parity scripts and explicit grid-control workflows.
When `sigma2` is omitted, `meldz.fit` estimates the alternative-model MLE and
plugs the same value into the null and alternative fits. Parity scripts may
still pass `sigma2` explicitly to compare against frozen R fixture values.


## Generate R Fixtures

If `validation/r_parity/fixtures` is missing or stale, regenerate it from the cloned
R repository:

```bash
cd work/Bayesian-emission-line-detection-public
Rscript scripts/write_r_fixtures.R
```

The fixture generation writes R summaries, grids, posteriors, selected point
evaluations, fitted line parameters, and related parity files for the three
reproducible-example spectra.

## Run Full-Grid Python Agreement Check

From the workspace root:

```bash
python3 validation/r_parity/scripts/run_reproducible_examples.py \
  --spectra spec_00004 spec_00033 spec_02263 \
  --grid full \
  --n-jobs 8 \
  --eta-moment-backend truncnorm-package \
  --output outputs/python_full_grid_all_examples.csv \
  --posterior-output outputs/python_full_grid_all_examples_posterior.csv \
  --posterior-plot outputs/python_full_grid_all_examples_posterior.png \
  --agreement-output outputs/python_full_grid_agreement_report.csv
```

The main report is:

```text
outputs/python_full_grid_agreement_report.csv
```

It contains Python and R values side by side, absolute differences, posterior
agreement diagnostics, runtime, and the numerical settings used for the run.

## Expected Agreement

On the current fixtures, the full-grid run gives:

| spectrum | runtime | log BF diff | zeta_hat diff | zeta mean diff | posterior L1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `spec_00004` | 10.09 s | 0.000003 | 0.0 | 2.86e-06 | 0.000010 |
| `spec_00033` | 11.48 s | 0.000163 | 0.0 | 8.49e-08 | 0.000094 |
| `spec_02263` | 10.73 s | 0.000009 | 0.0 | 2.14e-07 | 0.000036 |

The runner uses R-like MVN orthant probability settings by default:

```text
maxpts = 25000
abseps = 1e-3
releps = 0
```

These match the default `mvtnorm::pmvnorm()` accuracy used by the R fixture
generator. A stricter Python setting is available with `--mvn-cdf-preset strict`,
but it is not the parity target for the current R implementation.

## Posterior Predictive Figures

To reproduce manuscript-style posterior predictive plots for the same three
spectra, run:

```bash
python3 validation/r_parity/scripts/plot_posterior_predictive_examples.py \
  --spectra spec_00004 spec_00033 spec_02263 \
  --n-draws 5000 \
  --n-jobs 8 \
  --output outputs/python_posterior_predictive_examples.png \
  --summary-output outputs/python_posterior_predictive_examples.csv \
  --individual-dir outputs/posterior_predictive_examples
```

The combined figure is:

```text
outputs/python_posterior_predictive_examples.png
```

The individual spectrum figures are:

```text
outputs/posterior_predictive_examples/spec_00004.png
outputs/posterior_predictive_examples/spec_00033.png
outputs/posterior_predictive_examples/spec_02263.png
```

These figures are intended as a visual agreement check with the R manuscript
posterior predictive plots. They use the same posterior predictive construction,
but they do not attempt to match R's random-number stream draw for draw.

## Redshift Marginal Figures

To reproduce discrete marginal posterior plots for redshift, run:

```bash
python3 validation/r_parity/scripts/plot_redshift_marginals.py \
  --posterior-input outputs/python_full_grid_all_examples_posterior.csv \
  --spectra spec_00004 spec_00033 spec_02263 \
  --output outputs/python_redshift_marginals.png \
  --summary-output outputs/python_redshift_marginals.csv \
  --individual-dir outputs/redshift_marginals
```

The combined figure is:

```text
outputs/python_redshift_marginals.png
```

The individual spectrum figures are:

```text
outputs/redshift_marginals/spec_00004.png
outputs/redshift_marginals/spec_00033.png
outputs/redshift_marginals/spec_02263.png
```

These plots use vertical spikes rather than connected lines, which keeps narrow
and separated posterior modes visually faithful to the discrete grid.

## Test Commands

Fast structural and aggregation parity:

```bash
python3 validation/r_parity/tests/parity.py
```

Slow pointwise, grid, eta backend, runner, and report parity:

```bash
python3 validation/r_parity/tests/parity_slow.py
```

The slow suite currently exercises `truncnorm`, optional `rpy2`/`tmvtnorm`
parity when available, and multiprocessing paths. It should be run in a normal
local shell rather than the managed sandbox if process-pool behavior matters.

Current checkpoint on these fixtures:

```text
python3 validation/r_parity/tests/parity.py      17 tests, OK, 9.499 s
python3 validation/r_parity/tests/parity_slow.py 16 tests, OK, 83.003 s
```

The known `truncnorm` runtime warning and R locale startup warnings may appear
during these checks; they are not test failures.

## Notes

- The agreement report is the best artifact to share for a concise parity check.
- Tiny support mismatches can occur in very low-probability grid rows, where R
  reports `-Inf` and Python reports a finite but negligible log probability.
  The integrated evidence and redshift posterior diagnostics are the relevant
  comparison targets.
- The post-fit `eta_hat` step uses `truncnorm-package` by default to avoid an R
  runtime dependency in ordinary Python runs.
