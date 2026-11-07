# MELDz

Multiple Emission Line Detection and Redshift Inference.

`meldz` is a Bayesian method and Python package for simultaneous emission-line
detection and redshift inference from JWST spectra. Its standard comparison
distinguishes a structured common-redshift line system from a composite null
containing either a smooth background or one positive feature at a free
observed wavelength. Conditional on the structured model, MELDz evaluates a
redshift and line-width grid and marginalizes line intensities analytically
under a joint truncated-normal prior.

The Python package name is `meldz` to avoid conflicts with existing Python
packages named `meld` while keeping the project name MELDz.

## Documentation

- `docs/jwst_workflow.md`: current JWST-oriented fitting workflow.
- `docs/validation.md`: developer checks against the original R implementation.
- `docs/gaussian_evidence.md`: small-system Gaussian evidence calculation and numerical fallback.
- `examples/jwst_single_spectrum_walkthrough.ipynb`: rendered walkthrough using
  a legacy public `.dat` input with the current revision model, fit summaries,
  and plots.

## Citation And Related Work

If you use MELDz, please cite the manuscript:
[A scalable Bayesian framework for galaxy emission line detection and redshift
estimation](https://arxiv.org/abs/2603.24715).
The original R implementation for the manuscript is available at
[alexkuhn0115/Bayesian-emission-line-detection-public](https://github.com/alexkuhn0115/Bayesian-emission-line-detection-public).

This Python package ports the core manuscript workflow from R and adds a
Python-oriented interface for fitting and plotting.

## Data Acknowledgement Placeholder

The bundled example spectra use JWST-format data products. Before public
release or manuscript submission, add the appropriate JWST/MAST/STScI data
acknowledgement here, including the relevant program or proposal identifier.

## Install

From a local clone:

```bash
conda env update -f environment.yml
conda activate meldz
python3 -m pip install -e .
```

The default environment is Python-only. R is not required to run the standard
MELDz workflow.

For an existing Python environment, installing the package directly also
installs Astropy for FITS support together with the numerical and tabular
dependencies:

```bash
python3 -m pip install -e .
```

Astropy provides MELDz's standard FITS interface. The legacy manuscript `.dat`
adapter remains available for reproduction of the submitted analysis.

Optional R/rpy2 support for the `rpy2-tmvtnorm` eta-moment backend is kept in a
separate developer-validation environment:

```bash
conda env update -f environment-validation-r.yml
python3 -m pip install -e ".[r]"
```

## Quickstart: Grizli JWST FITS To Fit

Prepare private PASSAGE Par028 `spec1D.fits` files as one long CSV:

```bash
python3 scripts/prepare_jwst_fits.py \
  --data-dir /path/to/private/Par028_spec1D \
  --output /path/to/private/meldz_outputs/par028_spectra.csv
```

This reads the combined unversioned filter HDUs, applies the documented Par028
wavelength windows and validity checks, and uses `flux - contam` as the primary
response while retaining the raw columns for audit and sensitivity checks. It
does not use CWT or expert labels. See `docs/jwst_workflow.md` for the precise
convention and for handling missing filters.

```python
import meldz

data = meldz.load_prepared_spectrum(
    "/path/to/private/meldz_outputs/par028_spectra.csv", "00004"
)
setup = meldz.build_jwst_setup(data)
```

By default, MELDz uses the first and last retained wavelength in each filter.
An internal gap containing more than one expected missing wavelength cell
emits a data-quality warning but does not split the filter's line-eligibility
interval. Pass `observed_intervals=` explicitly to override this inference.
For prepared PASSAGE spectra, the background uses independent cubic B-spline
blocks with 4, 5, and 7 complete basis functions in F115W, F150W, and F200W.
Removing the constant direction already represented by the intercept leaves
15 spline coefficients.

## Legacy Manuscript `.dat` Example

The repository includes three raw `.dat` example spectra under
`examples/raw_jwst_dat/`. To run the same preprocessing path a user would use
for new data:

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir examples/raw_jwst_dat \
  --redshifts examples/raw_jwst_dat/redshifts.dat \
  --output outputs/prepared_example_spectra.csv
```

Fit one prepared spectrum and write summaries/plots:

```bash
python3 examples/fit_jwst_spectrum.py \
  --prepared-csv outputs/prepared_example_spectra.csv \
  --object-id 00004 \
  --observed-interval 1.013 1.283 \
  --observed-interval 1.330 1.671 \
  --observed-interval 1.751 2.240 \
  --grid full \
  --n-jobs auto \
  --output-dir outputs/example_fit
```

This writes a compact analysis bundle under `outputs/example_fit/00004/`:

```text
fit_summary.csv
runtime_summary.csv
hpd_set.csv
zeta_posterior.csv
posterior_odds_sensitivity.csv
posterior_predictive_summary.csv
posterior_parameter_draws.csv
observed_spectrum.png
map_fit.png
posterior_odds_sensitivity.png
posterior_predictive.png
redshift_eta_summary.png
```

The full grid is the manuscript JWST grid. For a quick syntax check only, pass
`--grid smoke`; that option is not a scientific fit. With `--n-jobs auto`,
MELDz uses available cores and defaults to one BLAS/LAPACK thread per worker to
avoid oversubscription.

For a browseable start-to-finish version with saved plots and tables, open
`examples/jwst_single_spectrum_walkthrough.ipynb` on GitHub.

This follows the public R preprocessing script for manuscript-format JWST files
named like `Par028_00004.specG115pG150pG200_1D.dat`: wavelengths are converted
from Angstroms to microns, and flux/error values are multiplied by `1e20`. The
object ID is parsed from the filename and optional astronomer redshifts are
merged from `redshifts.dat`.

For private data, keep both the raw files and the prepared CSV outside the
MELDz repository unless you intentionally want those files in the project
directory. The `outputs/` directory is ignored by git and is convenient for
bundled examples, but private processed spectra can still leak through manual
copying, archiving, or sharing of the working tree. A safer pattern is:

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir /path/to/private/dat_files \
  --redshifts /path/to/private/redshifts.dat \
  --output /path/to/private/meldz_outputs/my_prepared_spectra.csv
```

Then load one object in Python:

```python
import meldz

data = meldz.load_prepared_spectrum(
    "/path/to/private/meldz_outputs/my_prepared_spectra.csv",
    "00004",
)
setup = meldz.build_jwst_setup(
    data,
    observed_intervals=[
        (1.013, 1.283),
        (1.330, 1.671),
        (1.751, 2.240),
    ],
)
result = meldz.fit(
    data["flux"].to_numpy(float),
    setup.hyperparams,
    zeta_grid=setup.zeta_grid,
    delta_grid=setup.delta_grid,
)
```

`build_jwst_setup` uses the frozen revision defaults. The originally submitted
manuscript configuration remains available as `build_legacy_jwst_setup` for
reproducibility and sensitivity comparisons.

Observed wavelength intervals are required explicitly. This makes omitted
grisms or detector regions part of the auditable model setup rather than a
filename-dependent or silently inferred assumption. Supply one interval for
continuous coverage or multiple ordered, non-overlapping intervals for
disjoint coverage.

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

`meldz.fit` is an alias for `fit_composite_linedet`. It compares `M1`, the
structured common-redshift model, with `M0 = M00 \cup M01`, where `M00` is the
smooth background and `M01` adds one positive free-wavelength feature. The
default prior probabilities are `(0.80, 0.10, 0.10)` for `(M00, M01, M1)`,
and nuisance wavelength is integrated uniformly over observed support at a
default spacing of `0.000375` micrometers. All three components reuse the
plug-in `sigma2` estimated under `M1`.

The result reports `posterior_probability_m1`, the component probabilities,
the composite-null Bayes factor, decision indicators, nuisance-feature
summaries, and the usual structured-model fit products. The redshift
posterior, MAP, and HPD set remain conditional on `M1`; they are not averaged
with a pseudo-redshift under the null. `log_BF` is retained as the historical
structured-versus-smooth-only diagnostic and is written by the example as
`log_BF_smooth_only`; it is not the default detection statistic.

For compatibility or sensitivity analysis, call `fit_linedet_grid` explicitly.
That lower-level routine preserves the previous smooth-only comparison and its
model-specific-variance options.
The default HPD mass is the two-sided normal three-sigma convention,
`2 * Phi(3) - 1 = 0.9973002039367398`.

Posterior-odds sensitivity for the historical smooth-only comparison remains
available as an explicit diagnostic:

```python
odds = meldz.posterior_odds_summary(result["log_BF"], prior_prob_alt=0.1)
sensitivity = meldz.posterior_odds_sensitivity(result["log_BF"])
fig, ax = meldz.plot_posterior_odds_sensitivity(
    sensitivity,
    default_prior_prob_alt=0.1,
)
```

The returned summary includes `log_posterior_odds`, posterior model
probabilities, the equivalent `log_BF_detection_threshold`, and the resulting
posterior-odds detection decision.

Basic matplotlib helpers are exported for immediate visual checks:

```python
fig, ax = meldz.plot_spectrum(data)
fig, ax = meldz.plot_fitted_spectrum(data, result, setup.hyperparams)
fig, ax = meldz.plot_redshift_posterior(result["zeta_posterior"])
draws = meldz.sample_posterior_predictive(y, setup.hyperparams, result)
predictive_summary = meldz.posterior_predictive_summary(data, draws)
fig, ax = meldz.plot_posterior_predictive(predictive_summary)
parameter_draws = meldz.sample_posterior_parameters(
    y,
    setup.hyperparams,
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

## Developer Validation

R-transition fixtures, parity tests, and reproduction scripts live under
`validation/r_parity/`. They are useful for development and auditing the Python
port, but ordinary users should not need them. For details, see
`docs/validation.md`.

## Scope

MELDz is intended to provide reusable model fitting, JWST-oriented defaults,
small data adapters, and diagnostic plots. It is not meant to become the full
manuscript analysis repository. Large batch analyses, private data management,
reviewer-response experiments, and figure-regeneration pipelines should live in
separate analysis code that calls the `meldz` package.

The current public API expects observed flux values, wavelength/hyperparameter
metadata, lab-frame line definitions, line priors, missing detector intervals,
and grid choices for redshift and line width. See `docs/jwst_workflow.md` for
the current JWST-oriented workflow and limitations.
