# MELDz

Bayesian Multiple Emission Line Detection and Redshift Estimation.

`meldz` is a Python implementation of the emission-line detection model used in
the manuscript code. The stable package focuses on the R-parity implementation:
grid evaluation over redshift and line width with the line-intensity parameters
marginalized analytically under the joint truncated-normal prior.

The Python package name is `meldz` to avoid conflicts with existing Python
packages named `meld` while keeping the project name MELDz.

## Install

From a local clone:

```bash
conda env update -f environment.yml
conda activate meldz
python3 -m pip install -e .
```

For a lighter Python-only environment, install the package directly into an
environment with NumPy, SciPy, pandas, patsy, and `truncnorm` available:

```bash
python3 -m pip install -e .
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
    sigma2=sigma2,
    zeta_resolution=0.001,
)
```

`result` is a dictionary containing the log Bayes factor, redshift posterior,
HPD set, fitted line width, background summaries, and line-intensity summaries.

The lower-level R-parity API is also exported from `meldz`, including
`fit_linedet_grid`, `estimate_sigma2`, `load_hyperparams_from_fixture`, and
posterior predictive helpers.

## Reproducibility Fixtures

The repository includes frozen fixtures for three spectra from the R
reproducible example:

```text
fixtures/parity/spec_00004
fixtures/parity/spec_00033
fixtures/parity/spec_02263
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
  --n-jobs 1 \
  --eta-moment-backend truncnorm-package \
  --output outputs/python_full_grid_spec_00004.csv \
  --posterior-output outputs/python_full_grid_spec_00004_posterior.csv \
  --agreement-output outputs/python_full_grid_spec_00004_agreement.csv
```

Use `--n-jobs 8 --blas-threads 1` for a parallel grid run on an 8-core machine.

## Stable Code Versus Experiments

Stable R-parity code lives in:

```text
meldz/
scripts/run_reproducible_examples.py
scripts/plot_posterior_predictive_examples.py
scripts/plot_redshift_marginals.py
tests/
```

Exploratory sampler comparisons and extensions beyond the current R
implementation live under:

```text
experiments/sampler_comparisons/
```

Those scripts are useful for methodological comparisons with dynesty, SMC, and
future Julia/Pigeons experiments, but they are not part of the stable public API.

## Notes On New Spectra

The current public API expects the same ingredients as the manuscript model:
observed flux values, wavelength/hyperparameter metadata, lab-frame line
definitions, line priors, missing detector intervals, and grid choices for
redshift and line width. The included fixtures show the expected flat CSV
structure used by the parity harness. A more polished data-loading interface
for new spectra is planned after the parity package is stabilized.
