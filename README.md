# MELDz

Bayesian multiple emission-line detection and redshift estimation.

MELDz compares four explanations for an extracted spectrum: a smooth background
(`MB`), one positive feature (`MF`), one localized dip (`MD`), and emission lines
at a common redshift (`MZ`). Background coefficients and physically constrained
line intensities are marginalized analytically. Numerical integration supplies
model probabilities and the redshift posterior conditional on `MZ`.

## Install

```sh
python -m pip install -e ".[parallel,plots]"
```

Python 3.11 or later is required. The standard calculation does not require R.
`environment.yml` gives a Conda starting point. Numerical-library versions and
hardware affect timings and small multivariate-normal integration differences.

## Fit one extracted JWST spectrum

```python
import meldz

data = meldz.read_grizli_spec1d("Par028_02896.spec1D.fits")
setup = meldz.build_jwst_setup(data)
fit = meldz.fit(
    data.flux.to_numpy(), setup.hyperparams,
    setup.zeta_grid, setup.delta_grid,
    delta_prior_weights=setup.delta_prior_weights,
    n_jobs=8, blas_threads=1,
)
print(fit["model_probabilities"])
print(fit["detected"])
print(fit["zeta_posterior"])
```

Put multiprocessing calls inside `if __name__ == "__main__":` in a script on
platforms that start workers with `spawn`. Use `n_jobs=1` for an interactive
session without an importable main module.

## Finalized JWST defaults

The input adapter uses contamination-subtracted Grizli fluxes and the published
PASSAGE wavelength windows. The preset uses the 15-line inventory, a zero-centered
background intercept with scale 10, coefficient scale 30, and regional cubic
splines with dimensions 6, 7 and 9. Their knots retain the original 4/5/7-basis
interiors and add the sixth observed wavelength from each boundary.

The total-intensity priors have mean/SD 0.10/0.05 for Halpha+[NII] and [OIII], and
0.05/0.025 for other features. Independent [OII] and [SII] component priors use
blue-to-red mean ratios 1:1.5 and 1.4:1, preserving each feature's total mean and
variance. Physical line-ratio constraints remain separate from these allocations.

The default redshift grid is 0.001 through 3.999, with a scaled Beta(3,3) prior.
Five midpoint width nodes cover Uniform(1,3). Free-feature locations use spacing
0.000375 micrometers on observed support. Prior model probabilities are
MB/MF/MD/MZ = 0.7/0.1/0.1/0.1; reporting requires p(MZ) > 0.9973.
Variance is estimated once under MZ and shared by all four models.

`fit_four_models` is the explicit name of `fit`. The lower-level two- and
three-model functions remain available for other applications; use their
explicit names when those comparisons are intended.

## Predictive checks and sensitivity

`sample_four_model_predictive` samples the modal model or a named component.
`build_jwst_setup` accepts explicit background-basis and boundary-knot options.
`average_line_profiles_over_cells` in `meldz.model` supplies the observation-model
sensitivity check; ordinary pointwise profiles remain the default. See
[the workflow](docs/jwst_workflow.md) and the separate paper reproduction repository
for experiments and figure generation.

## Validation and origin

```sh
python -m unittest discover -s tests
```

The package ports the authors' original R implementation, available at
https://github.com/alexkuhn0115/Bayesian-emission-line-detection-public.
Developer validation materials are in `validation/` and `docs/validation.md`.
The package is licensed under the MIT license. Scientific data are not licensed
by the software license; obtain the PASSAGE products from their cited release.
