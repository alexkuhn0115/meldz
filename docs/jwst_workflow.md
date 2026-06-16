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

The current low-level API expects these pieces in the same structure used by
the manuscript model. The validation fixtures under
`validation/parity/fixtures` show the flat CSV representation used for parity
checks.

## Defaults

The manuscript JWST hyperparameters are treated as the reference default setup.
They are appropriate for reproducing the included examples and for nearby JWST
analyses using the same preprocessing assumptions.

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

## Current Limitations

The first user-facing workflow is JWST-oriented. A cleaner helper for going from
new spectrum tables to a complete `hyperparams` object is still being designed.
Until then, the validation fixtures and reproducible-example scripts are the
most concrete examples of the expected model inputs.
