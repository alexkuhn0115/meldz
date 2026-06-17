# Python Reproducible Examples

This is a detailed validation note. For the shorter public-facing validation
guide, see `docs/validation.md`.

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
in `environment-validation-r.yml`:

```bash
conda env update -f environment-validation-r.yml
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

Exploratory functions that go beyond the current R implementation live in
`experiments.sampler_comparisons.extensions`. These are kept separate from the parity-focused model code.
For example, `explicit_eta_log_likelihood` evaluates the fixed-eta likelihood
using the same background-marginal, projected algebra as the R-parity
marginalized likelihood. This is the appropriate target for checking that
numerical integration over eta recovers the existing marginalized calculation.
The current extension checks cover an inactive-redshift case, a two-dimensional
eta numerical integration check, and a three-dimensional active-eta identity
check.

The first sigma2 extension uses a log-uniform prior,
`p(sigma2) proportional to 1 / sigma2`, truncated to `[0.2, 30]` by default.
The lower bound matches the R optimizer bound, while the upper bound is intended
to include rare noisy spectra with much larger fitted variances.
The null-model evidence can now also be integrated over this prior with
`integrated_null_log_evidence`, which performs one-dimensional quadrature over
`log(sigma2)`.
The matching fixed-redshift, fixed-width alternative helper is
`integrated_marginalized_alt_loge`; it keeps eta marginalized and integrates
sigma2 over the same prior. This is the first plugin-versus-integrated sigma2
comparison path.

For a basic reduced-grid redshift-posterior comparison, run:

```bash
python3 experiments/sampler_comparisons/compare_sigma2_integration_reduced_grid.py \
  --spectrum spec_00004 \
  --posterior-threshold 1e-3 \
  --n-sigma2-grid 9 \
  --sigma2-quadrature legendre \
  --summary-output outputs/sigma2_integration_reduced_grid_spec_00004_summary.csv \
  --posterior-output outputs/sigma2_integration_reduced_grid_spec_00004_posterior.csv \
  --plot-output outputs/sigma2_integration_reduced_grid_spec_00004.png
```

This selects the redshift values whose plugin posterior mass exceeds the
threshold, keeps all exported delta values, and compares plugin sigma2 to a
fixed-grid log-sigma2 integration on the same reduced support.
The `--sigma2-quadrature` option can be `midpoint` or `legendre`.

For a selected-point eta-marginalization check at fixed plugin sigma2, run:

```bash
python3 experiments/sampler_comparisons/compare_eta_marginalization_selected_points.py \
  --spectrum spec_00004 \
  --n-eta-grid 61 \
  --points 1.0,1.0 2.999,1.0 3.837,1.0 2.0,1.0 \
  --output outputs/eta_marginalization_selected_points_spec_00004.csv
```

This compares the analytic eta-marginalized fixed-point evidence to an explicit
finite-grid eta integration for small active-eta dimension. Points with active
eta dimension above the configured limit are skipped and reported with their
implied grid size.

For sampler-facing experiments at fixed sigma2, `experiments.sampler_comparisons.extensions` exposes
`marginalized_eta_sampler_kernel(theta, y, hyperparams, sigma2)` for
`theta = (zeta, delta)`. It returns the continuous log posterior kernel with eta
marginalized, including the redshift and line-width priors but excluding grid
cell-volume factors.
The companion `marginalized_eta_prior_transform(u, hyperparams)` maps
unit-cube coordinates to `(zeta, delta)` using the scaled beta redshift prior
and a uniform line-width prior on `[1, 3]`.

A minimal dynesty interface smoke run is available with:

```bash
python3 experiments/sampler_comparisons/run_dynesty_marginalized_eta_smoke.py \
  --spectrum spec_00004 \
  --nlive 50 \
  --dlogz 10 \
  --maxiter 50 \
  --sample unif \
  --bound single \
  --output outputs/dynesty_marginalized_eta_smoke_spec_00004.csv
```

This verifies that the prior transform and likelihood run end to end. It is not
a converged evidence comparison; larger runs spend substantial time in the
fixed-point MVN orthant probability calculations.

A more interpretable local smoke test restricts dynesty to the dominant
`spec_00004` redshift mode and compares against the grid approximation
conditional on the same prior window:

```bash
python3 experiments/sampler_comparisons/run_dynesty_marginalized_eta_smoke.py \
  --spectrum spec_00004 \
  --nlive 100 \
  --dlogz 1 \
  --maxiter 1000 \
  --sample unif \
  --bound single \
  --zeta-lower 3.82 \
  --zeta-upper 3.85 \
  --delta-lower 1.0 \
  --delta-upper 3.0 \
  --output outputs/dynesty_marginalized_eta_restricted_spec_00004.csv
```

With these bounds, the script reports the restricted prior mass and compares
dynesty to a conditional local grid reference. That local evidence is useful for
checking sampler behavior around a known mode, but it is not the global model
evidence.

The matching restricted explicit-eta smoke run is:

```bash
python3 experiments/sampler_comparisons/run_dynesty_explicit_eta_smoke.py \
  --spectrum spec_00004 \
  --nlive 100 \
  --dlogz 1 \
  --maxiter 1000 \
  --sample unif \
  --bound single \
  --zeta-lower 3.82 \
  --zeta-upper 3.85 \
  --delta-lower 1.0 \
  --delta-upper 3.0 \
  --eta-box-scale 4 \
  --output outputs/dynesty_explicit_eta_restricted_spec_00004.csv
```

This uses a finite uniform eta box and folds the truncated-normal eta prior into
the likelihood, so it is a local finite-box approximation rather than the exact
global explicit-eta evidence.

The same explicit-eta script can be used as a full-redshift stress test by
including all 13 eta coordinates and selecting the active subset at each
redshift:

```bash
python3 experiments/sampler_comparisons/run_dynesty_explicit_eta_smoke.py \
  --spectrum spec_00004 \
  --full-redshift \
  --nlive 100 \
  --dlogz 5 \
  --maxiter 1000 \
  --sample rslice \
  --bound single \
  --delta-lower 1.0 \
  --delta-upper 3.0 \
  --eta-box-scale 4 \
  --output outputs/dynesty_explicit_eta_full_spec_00004_rslice.csv
```

This is useful for diagnosing sampler behavior over the global multimodal
posterior, but it should be treated as a rough smoke check unless run with a
substantially larger nested-sampling budget.

The explicit-eta target can also be stratified into fixed-active-set redshift
partitions and then combined by redshift prior mass:

```bash
python3 experiments/sampler_comparisons/run_dynesty_partitioned_explicit_eta.py \
  --spectrum spec_00004 \
  --nlive 50 \
  --dlogz 5 \
  --maxiter 300 \
  --sample rwalk \
  --bound single \
  --eta-box-scale 4 \
  --n-jobs 4 \
  --blas-threads 1 \
  --output outputs/dynesty_partitioned_explicit_eta_spec_00004_all.csv \
  --summary-output outputs/dynesty_partitioned_explicit_eta_spec_00004_all_summary.csv
```

This is a stratified finite-eta-box approximation: each partition conditions on
its redshift interval, and the script combines the conditional log evidences as
`logsumexp(log prior_mass_j + logZ_j)`.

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
