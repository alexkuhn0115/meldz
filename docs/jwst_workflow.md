# JWST Workflow

MELDz currently targets the JWST emission-line detection workflow used in the
manuscript examples. The default modeling assumptions are intended for spectra
preprocessed in the same style.

## Inputs

At minimum, a fit needs:

- observed wavelengths;
- observed flux values on the same wavelength grid;
- the JWST/manuscript hyperparameter configuration;
- laboratory-frame emission-line definitions;
- line-intensity prior parameters;
- missing detector intervals;
- a redshift grid;
- a line-width grid.

The current low-level API expects these pieces explicitly. A JWST preset
builder for the manuscript defaults is the next user-facing layer: it should
construct the line list, prior hyperparameters, detector gaps, background
basis, and default redshift/line-width grids from a prepared spectrum table.

## Preparing Raw `.dat` Files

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

For private collaborator-provided data, keep raw files outside the MELDz
repository and pass their existing paths directly:

```bash
python3 scripts/prepare_jwst_dat.py \
  --data-dir /path/to/private/dat_files \
  --redshifts /path/to/private/redshifts.dat \
  --output outputs/my_prepared_spectra.csv
```

For a single fit, load one object from the prepared CSV:

```python
import meldz

data = meldz.load_prepared_spectrum("outputs/my_prepared_spectra.csv", "00004")
```

The long CSV is meant to be convenient for batch processing and easy to audit,
while `load_prepared_spectrum` keeps one-spectrum workflows simple.

This preparation step handles raw data scaling and object-ID bookkeeping. It
does not yet build the full model configuration needed for a scientific fit.

## Defaults

The manuscript JWST hyperparameters are the reference default setup. They should
be exposed through a small preset builder rather than through validation
fixtures. That builder should be the standard route for JWST spectra using the
same preprocessing assumptions.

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
    hyperparams,
    zeta_grid=zeta_grid,
    delta_grid=delta_grid,
)
```

Here `y` is the flux vector, `hyperparams` contains the model configuration, and
`zeta_grid` and `delta_grid` define the redshift and line-width grid used for
integration.

By default, MELDz estimates the alternative-model MLE for `sigma2` with
`cov_case=1` and uses that plug-in value for both the null and alternative
fits, matching the manuscript workflow. An explicit `sigma2=` value can be
provided for validation or sensitivity checks, but this is not the recommended
default user path.

## Outputs

The result includes:

- log Bayes factor;
- alternative and null log evidences;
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
fig, ax = meldz.plot_fitted_spectrum(data, result, hyperparams)
fig, ax = meldz.plot_redshift_posterior(result["zeta_posterior"])
```

For posterior predictive checks:

```python
draws = meldz.sample_posterior_predictive(y, hyperparams, result)
predictive = meldz.posterior_predictive_summary(data, draws)
fig, ax = meldz.plot_posterior_predictive(predictive)
```

For a compact view of multimodal redshift support and the corresponding line
configurations:

```python
parameter_draws = meldz.sample_posterior_parameters(
    y,
    hyperparams,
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

The first user-facing workflow is JWST-oriented. A helper for going from
prepared spectrum tables to a complete `hyperparams` object is still being
designed. Until then, users can prepare raw `.dat` files and inspect spectra,
but full fits require supplying the model configuration explicitly.

R-parity fixtures and migration checks live under `validation/r_parity/` and
are documented in `docs/validation.md`. They are developer-validation material,
not the intended user workflow.
