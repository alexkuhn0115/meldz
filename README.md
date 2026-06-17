# MELDz

Bayesian Multiple Emission Line Detection and Redshift Estimation.

`meldz` is a Python package for Bayesian redshift estimation and multiple
emission-line detection in JWST spectra. The current implementation focuses on
the manuscript model: grid
evaluation over redshift and line width with the line-intensity parameters
marginalized analytically under a joint truncated-normal prior.

The Python package name is `meldz` to avoid conflicts with existing Python
packages named `meld` while keeping the project name MELDz.

## Documentation

- `docs/jwst_workflow.md`: current JWST-oriented fitting workflow.
- `docs/validation.md`: R parity fixtures and reproducibility checks.
- `docs/experiments.md`: sampler-comparison and model-extension scripts.

## Install

From a local clone:

```bash
conda env update -f environment.yml
conda activate meldz
python3 -m pip install -e .
```

The default environment is Python-only. R is not required to run the standard
MELDz workflow or the fast parity checks.

For an existing Python environment with NumPy, SciPy, pandas, patsy, and
`truncnorm` available, install the package directly:

```bash
python3 -m pip install -e .
```

Optional R/rpy2 support for the `rpy2-tmvtnorm` eta-moment backend is kept in a
separate validation environment:

```bash
conda env update -f environment-validation-r.yml
python3 -m pip install -e ".[r]"
```

## Quickstart Example

Run one bundled spectrum end to end:

```bash
python3 examples/fit_and_plot_fixture.py \
  --spectrum spec_00004 \
  --grid full \
  --n-jobs auto \
  --output-dir outputs/example_fit
```

This writes a compact analysis bundle under
`outputs/example_fit/spec_00004/`:

```text
fit_summary.csv
runtime_summary.csv
hpd_set.csv
zeta_posterior.csv
posterior_predictive_summary.csv
posterior_parameter_draws.csv
observed_spectrum.png
map_fit.png
posterior_predictive.png
redshift_eta_summary.png
```

The default example uses the full redshift grid and parallelizes over available
cores with `--n-jobs auto`. Pass an integer such as `--n-jobs 8` to control the
number of workers explicitly. When `--n-jobs > 1`, the example defaults to
`--blas-threads 1` so BLAS/LAPACK does not oversubscribe cores inside each
worker. For a quick syntax check only, use `--grid smoke`; that option uses a
restricted fixture grid and should not be treated as a scientific fit.

## Preparing Raw JWST `.dat` Spectra

The repository includes three raw `.dat` example spectra under
`examples/raw_jwst_dat/`. To run the same preprocessing path a user would use
for new data:

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir examples/raw_jwst_dat \
  --redshifts examples/raw_jwst_dat/redshifts.dat \
  --output outputs/prepared_example_spectra.csv
```

This follows the public R preprocessing script for manuscript-format JWST files
named like `Par028_00004.specG115pG150pG200_1D.dat`: wavelengths are converted
from Angstroms to microns, and flux/error values are multiplied by `1e20`. The
object ID is parsed from the filename and optional astronomer redshifts are
merged from `redshifts.dat`.

For private data, the safest pattern is to keep the raw files outside the
MELDz repository and pass their existing paths directly:

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir /path/to/private/dat_files \
  --redshifts /path/to/private/redshifts.dat \
  --output outputs/my_prepared_spectra.csv
```

Then load one object in Python:

```python
import meldz

data = meldz.load_prepared_spectrum("outputs/my_prepared_spectra.csv", "00004")
```

## Python API

The canonical Python entry point is:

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

`result` is a dictionary containing the log Bayes factor, redshift posterior,
HPD set, fitted line width, background summaries, and line-intensity summaries.
By default, `meldz.fit` estimates the alternative-model MLE for `sigma2` and
uses that plug-in value for both null and alternative fits, matching the
manuscript workflow. Advanced users can still pass `sigma2=` explicitly for
validation or sensitivity checks.
The default HPD mass is the two-sided normal three-sigma convention,
`2 * Phi(3) - 1 = 0.9973002039367398`.

Basic matplotlib helpers are exported for immediate visual checks:

```python
fig, ax = meldz.plot_spectrum(data)
fig, ax = meldz.plot_fitted_spectrum(data, result, hyperparams)
fig, ax = meldz.plot_redshift_posterior(result["zeta_posterior"])
draws = meldz.sample_posterior_predictive(y, hyperparams, result)
predictive_summary = meldz.posterior_predictive_summary(data, draws)
fig, ax = meldz.plot_posterior_predictive(predictive_summary)
parameter_draws = meldz.sample_posterior_parameters(
    y,
    hyperparams,
    result,
    inactive_value=0.0,
    include_fixed_companions=True,
)
fig, axes = meldz.plot_redshift_eta_summary(parameter_draws, result)
```

`plot_spectrum` shows the reported-error envelope by default. `plot_fitted_spectrum`
omits that envelope by default, groups close line labels, and keeps fixed-ratio
companion markers visible; pass `show_errors=True` to include the reported-error
curves on the fitted plot. `plot_redshift_eta_summary` stacks the redshift
marginal posterior over an HPD-grouped line-intensity activation map.

If you installed into an environment without matplotlib, add the plotting
extra:

```bash
python3 -m pip install -e ".[plots]"
```

The lower-level R-parity API is also exported from `meldz`, including
`fit_linedet_grid`, `estimate_sigma2`, `load_hyperparams_from_fixture`, and
posterior predictive helpers.

## Validation Fixtures

The repository includes frozen validation fixtures for three spectra from the R
reproducible example:

```text
validation/parity/fixtures/spec_00004
validation/parity/fixtures/spec_00033
validation/parity/fixtures/spec_02263
```

These allow the Python implementation to test itself without requiring R to be
installed.

Run the fast parity suite:

```bash
python3 tests/parity.py
```

Run the full-grid reproducible example for one spectrum:

```bash
python3 scripts/run_reproducible_examples.py \
  --spectra spec_00004 \
  --grid full \
  --n-jobs 8 \
  --eta-moment-backend truncnorm-package \
  --output outputs/python_full_grid_spec_00004.csv \
  --posterior-output outputs/python_full_grid_spec_00004_posterior.csv \
  --agreement-output outputs/python_full_grid_spec_00004_agreement.csv
```

Use `--blas-threads 1` if your BLAS/LAPACK setup also tries to use multiple
threads inside each worker.

For more detail, see `docs/validation.md`.

## Experiments

Exploratory sampler comparisons and model extensions live under `experiments/`.
Those scripts are useful for methodological comparisons with dynesty, SMC, and
future Julia/Pigeons work, but they are not part of the stable public API. See
`docs/experiments.md`.

## Notes On New Spectra

The current public API expects the same ingredients as the manuscript model:
observed flux values, wavelength/hyperparameter metadata, lab-frame line
definitions, line priors, missing detector intervals, and grid choices for
redshift and line width. See `docs/jwst_workflow.md` for the current
JWST-oriented workflow and limitations.
