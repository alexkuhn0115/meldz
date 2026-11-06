# JWST Workflow

MELDz currently targets the JWST emission-line detection workflow used in the
manuscript examples. The default modeling assumptions are intended for spectra
preprocessed in the same style.

Astropy is a core MELDz dependency and provides the standard FITS interface for
current JWST products. Grizli `spec1D.fits` files are the standard input for the
PASSAGE Par028 workflow. The legacy `.dat` adapter remains available only for
reproducing the submitted analysis.

## Inputs

At minimum, a fit needs:

- observed wavelengths;
- observed flux values on the same wavelength grid;
- observed filter labels from which actual wavelength segments can be derived;
- the JWST/manuscript hyperparameter configuration;
- laboratory-frame emission-line definitions;
- line-intensity prior parameters;
- missing detector intervals;
- a redshift grid;
- a line-width grid.

For JWST spectra, `meldz.build_jwst_setup` constructs these pieces from a
prepared spectrum table using the frozen revision defaults: the PASSAGE core
line inventory, feature-level line-intensity priors, physical line-ratio
constraints, background basis settings, and redshift/line-width grids. One
actual wavelength interval is derived from the retained observations in each
filter using its first and last wavelength. By default, an internal gap
containing more than one expected missing wavelength cell emits a data-quality
warning but does not split line eligibility. Such spectra can then be removed
by a documented preprocessing rule. A caller may instead supply explicit
intervals for reproduction or an application-specific coverage rule.
Prepared spectra carrying PASSAGE filter labels use independent cubic
B-spline blocks with 4, 5, and 7 complete basis functions in F115W, F150W,
and F200W. Their shared constant direction is removed because the model has a
separate intercept, leaving 15 spline coefficients.

## Preparing Grizli `spec1D.fits` Files

Prepare all Par028 spectra in a private directory as one auditable long CSV:

```bash
python3 scripts/prepare_jwst_fits.py \
  --data-dir /path/to/private/Par028_spec1D \
  --output /path/to/private/meldz_outputs/par028_spectra.csv
```

For each available filter, MELDz reads the single unversioned combined HDU.
HDU versions associated with individual orientations remain available for
diagnostics but are not duplicated in the primary spectrum. Rows must have
finite `wave`, `flux`, `contam`, and `ferr`, with `ferr > 0` and `npix > 0`.
Wavelengths are converted from Angstroms to microns and restricted to
`meldz.PASSAGE_PAR028_FILTER_INTERVALS_UM`:

```python
{"F115W": (1.013, 1.283), "F150W": (1.330, 1.671), "F200W": (1.751, 2.240)}
```

The primary response is `flux - contam`; `ferr` is not altered. The output also
retains `raw_flux`, `contam`, `filter`, and `npix` so the transformation remains
auditable. Preparation does not use CWT detections, redshifts, or expert labels.
Missing filters are allowed, and row-level validity cuts mean spectra may retain
different wavelength cells.

```python
import meldz

data = meldz.load_prepared_spectrum(
    "/path/to/private/meldz_outputs/par028_spectra.csv", "00004"
)
setup = meldz.build_jwst_setup(data)
```

The inferred outer bounds are the first and last retained wavelengths in each
filter, rather than the nominal filter boundaries. Consequently, an emission
line is eligible only when its shifted center lies between the actual outer
endpoints of an observed filter. Use
`meldz.observed_intervals_from_filters(data)` to inspect those intervals
directly. Internal gaps are warned about but do not alter eligibility.

Pass `--keep-contamination` only for a targeted raw-flux sensitivity check.

## Legacy `.dat` Reproduction

For manuscript-format JWST spectra named like
`Par028_00004.specG115pG150pG200_1D.dat`, MELDz can prepare a whole directory
as one long CSV. The bundled three-spectrum example can be prepared with:

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir examples/raw_jwst_dat \
  --redshifts examples/raw_jwst_dat/redshifts.dat \
  --output outputs/prepared_example_spectra.csv
```

This mirrors the public R preprocessing script: wavelengths are divided by
`10000` to convert Angstroms to microns, and flux/error values are multiplied
by `1e20`. Object IDs are parsed from filenames; optional redshift metadata is
merged by `full_objid`.

For private collaborator-provided data, keep both raw files and prepared
outputs outside the MELDz repository unless you intentionally want those files
inside the project directory. The repo-local `outputs/` directory is ignored by
git and is useful for bundled examples, but private processed spectra can still
be exposed by manual copying, archiving, or sharing of the working tree.

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir /path/to/private/dat_files \
  --redshifts /path/to/private/redshifts.dat \
  --output /path/to/private/meldz_outputs/my_prepared_spectra.csv
```

For a single fit, load one object from the prepared CSV:

```python
import meldz

data = meldz.load_prepared_spectrum(
    "/path/to/private/meldz_outputs/my_prepared_spectra.csv",
    "00004",
)
```

The long CSV is meant to be convenient for batch processing and easy to audit,
while `load_prepared_spectrum` keeps one-spectrum workflows simple.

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

## Defaults

The revision JWST specification is exposed through `meldz.build_jwst_setup`.
It uses the PASSAGE-informed revision line inventory; strong and weak
feature-level truncated-normal location/scale hyperparameters `(0.10, 0.05)`
and `(0.05, 0.025)`; a Beta(3, 3) redshift prior on `(0, 4]`, evaluated on a
grid from `0.001` through `3.999`; and line-width values `[1, 1.5, 2, 2.5, 3]`.
The higher-scale feature prior remains available through
`PASSAGE_PRIOR_CONFIGURATIONS["higher_scale_sensitivity"]`. The originally
submitted manuscript specification
remains available explicitly as `meldz.build_legacy_jwst_setup` for parity
checks and sensitivity analyses.

The standard high-level comparison uses component priors
`P(M00)=0.80`, `P(M01)=0.10`, and `P(M1)=0.10`. The free wavelength under
`M01` is uniform over observed support and uses midpoint quadrature with a
default `0.000375`-micrometer spacing.

The defaults should not yet be read as instrument-general. Other instruments,
or substantially different JWST preprocessing choices, may require different
wavelength support, missing interval definitions, line lists, background bases,
or prior scales.

## Fitting

The core entry point is:

```python
import meldz

result = meldz.fit(
    y,
    setup.hyperparams,
    zeta_grid=setup.zeta_grid,
    delta_grid=setup.delta_grid,
)
```

Here `y` is the flux vector and `setup` is returned by an explicit coverage
specification:

```python
setup = meldz.build_jwst_setup(
    data,
    observed_intervals=[
        (1.013, 1.283),
        (1.330, 1.671),
        (1.751, 2.240),
    ],
)
```

Intervals are expressed in the same wavelength units as `data`, must be
ordered and non-overlapping, and must collectively contain every supplied
wavelength. Each interval must contain observations. A single interval handles
continuous coverage; any subset of disjoint intervals handles fewer grisms or
other missing detector regions without changing `meldz.fit`.

`meldz.fit` is the standard composite comparison and is an alias for
`meldz.fit_composite_linedet`. It estimates the additive `sigma2` under `M1`
and reuses that plug-in value under `M00` and `M01`. The returned
`posterior_probability_m1` drives the standard decisions: greater than `0.5`
for a structured detection and greater than `0.9973` for a high-confidence
structured detection.

Call `meldz.fit_linedet_grid` explicitly for the historical
structured-versus-smooth-only calculation, including model-specific variance
experiments. Its `log_BF` remains available in composite results as a
smooth-only diagnostic but does not define the standard decision.

## Outputs

The result includes:

- component evidences and posterior probabilities for `M00`, `M01`, and `M1`;
- the composite-null Bayes factor and decision indicators;
- the historical smooth-only log Bayes factor as a diagnostic;
- redshift posterior;
- HPD set;
- fitted line width;
- background summaries;
- line-intensity summaries;
- posterior predictive helpers through the lower-level API.

## Plotting

MELDz includes small matplotlib helpers for common visual checks:

```python
fig, ax = meldz.plot_spectrum(data)
fig, ax = meldz.plot_fitted_spectrum(data, result, setup.hyperparams)
fig, ax = meldz.plot_redshift_posterior(result["zeta_posterior"])
```

For posterior predictive checks:

```python
draws = meldz.sample_posterior_predictive(y, setup.hyperparams, result)
predictive = meldz.posterior_predictive_summary(data, draws)
fig, ax = meldz.plot_posterior_predictive(predictive)
```

The goodness-of-fit interface adds global and wavelength-local diagnostics to
these predictive draws. For a composite result, it checks `M1` when
`structured_detected` is true and the smooth member of the null otherwise.
Legacy smooth-only result dictionaries retain the historical `log_BF` routing
fallback:

```python
diagnostics = meldz.posterior_predictive_check(
    y,
    setup.hyperparams,
    result,
    n_draws=1000,
    seed=20260901,
    delta_grid=setup.delta_grid,
    segment_labels=data["filter"].to_numpy(),
)
fig, axes = meldz.plot_posterior_predictive_diagnostics(
    diagnostics["wavelength"]
)
```

Constrained line-intensity draws use rejection sampling when practical and
otherwise initialize coordinate Gibbs sampling at the constrained posterior
mean, followed by burn-in. By default, a PPC remains unavailable unless the
estimated effective number of line-intensity draws reaches `n_draws`. For a
sampling audit, pass `require_full_eta_ess=False`; the returned summary then
reports `eta_raw_draws`, `eta_effective_draws`, and
`eta_ess_requirement_met` without discarding a completed lower-ESS draw set.
This option changes only diagnostic sampling, not the fitted model or Bayes
factor.

For a new spectrum, fitting and checking can be requested together:

```python
checked = meldz.fit_and_check(
    y,
    setup.hyperparams,
    setup.zeta_grid,
    setup.delta_grid,
    n_ppc_draws=1000,
    ppc_seed=20260901,
    segment_labels=data["filter"].to_numpy(),
)
result = checked["fit"]
diagnostics = checked["diagnostics"]
```

For standardized residual vector `r`, the global discrepancies are the mean
squared residual, `max(abs(r))`, and `median(abs(r))`. The latter is named
`MAD` in the manuscript definition and is not recentered by the sample median.
The local posterior predictive p-values are two-sided. A diagnostic `poor_fit`
flag is set when five cells in one observed filter interval have local p-values
at most 0.05; a run cannot cross a wavelength gap. This flag accompanies the
fit for model assessment and never changes the Bayes factor or emission-line
detection decision.

For a compact view of multimodal redshift support and the corresponding line
configurations:

```python
parameter_draws = meldz.sample_posterior_parameters(
    y,
    setup.hyperparams,
    result,
    inactive_value=0.0,
    include_fixed_companions=True,
)
fig, axes = meldz.plot_redshift_eta_summary(
    parameter_draws,
    result,
    prob_scale="log",
    cmap="gray_r",
)
```

If matplotlib is not already installed, use:

```bash
python3 -m pip install -e ".[plots]"
```

`plot_spectrum` uses `wavelength`, `flux`, and either `err` or `error` columns
by default. The dotted grey curves show plus/minus two reported standard errors
around the observed flux values.

`plot_fitted_spectrum` overlays the posterior mean background and constrained
line fit at the marginal MAP redshift. Line amplitudes use the constrained
posterior mean conditional on the displayed redshift and fitted line width, not
the unconstrained least-squares values. By default, the fitted plot omits the
reported-error envelope and groups nearby line labels; pass `show_errors=True`
or `group_line_labels=False` to change those display choices.

## Current Limitations

The first user-facing workflow is JWST-oriented and targets the manuscript
preprocessing assumptions. Other instruments, or substantially different JWST
preprocessing choices, may require custom line lists, detector gaps, background
bases, or prior scales.

The JWST `.dat` reader is a lightweight package adapter, not a full manuscript
analysis pipeline. Large private-data runs, figure regeneration, reviewer
experiments, and batch analyses over controlled datasets are better kept in a
separate analysis repository that depends on MELDz.

R-parity fixtures and migration checks live under `validation/r_parity/` and
are documented in `docs/validation.md`. They are developer-validation material,
not the intended user workflow.
