# JWST/NIRISS workflow

Start with the [single-spectrum walkthrough](../examples/jwst_single_spectrum_walkthrough.ipynb)
for an executed example using the bundled synthetic spectrum.

## Read a spectrum

```python
import meldz

data = meldz.read_grizli_spec1d("path/to/spectrum.spec1D.fits", object_id="example")
setup = meldz.build_jwst_setup(data)
```

The reader accepts combined, unversioned `F115W`, `F150W`, and `F200W` table
extensions containing `wave`, `flux`, `ferr`, `contam`, and `npix`. It skips
orientation-specific extensions, invalid measurements, and nonpositive errors
or pixel counts. The default wavelength windows are `(1.013, 1.283)`,
`(1.330, 1.671)`, and `(1.751, 2.240)` micrometers, with endpoints excluded.
These windows and the retained `filter` labels identify the observed regions.

Input wavelengths are in angstroms and fluxes and standard errors are in
`erg s^-1 cm^-2 angstrom^-1`. The reader converts wavelengths to micrometers,
multiplies fluxes and errors by `1e20`, and subtracts `contam` from `flux`.
The returned pandas data frame contains `wavelength`, `flux`, `err`, and
`filter`, together with the input metadata used in preparation.
Use `object_id` for arbitrary filenames; it is inferred automatically from
names of the form `Par028_02896.spec1D.fits`.

## Fit and interpret the four models

```python
result = meldz.fit(
    data.flux.to_numpy(), setup.hyperparams,
    zeta_grid=setup.zeta_grid,
    delta_grid=setup.delta_grid,
    delta_prior_weights=setup.delta_prior_weights,
    zeta_resolution=setup.zeta_resolution,
    n_jobs=1,
)
```

`fit` is the four-model entry point, also available as `fit_four_models`.
The models share a background and an additional variance estimated under `MZ`:

- `MB`: background only.
- `MF`: background and one positive feature with a freely varying wavelength.
- `MD`: background and one negative feature with a freely varying wavelength.
- `MZ`: background and physically related emission lines at a common redshift.

Useful returned fields are:

| Field | Meaning |
| --- | --- |
| `model_probabilities` | Posterior probabilities of `MB`, `MF`, `MD`, and `MZ` |
| `selected_model` | Model with greatest posterior probability |
| `detected` | Whether the posterior probability of `MZ` exceeds the reporting threshold |
| `zeta_posterior` | Conditional redshift grid and posterior probability masses under `MZ` |
| `zeta_hat` | Marginal MAP redshift conditional on `MZ` |
| `hpd_set` | Conditional HPD intervals, allowing disconnected components |
| `sigma2` | Estimated additional variance shared by the four models |

A preferred redshift under `MZ` is available even when `detected` is false.
Model comparison determines whether there is enough evidence to report it as
an emission-line detection. `selected_model` and `detected` also answer different
questions: `MZ` can be the most probable model without exceeding the reporting
threshold.

## Configure the model

`build_jwst_setup` supplies the 15-line inventory, separate cubic-spline
backgrounds in the three regions, physical line-ratio constraints, and priors.
The background bases have dimensions 6, 7, and 9, including the added
near-boundary knots. The combined background is represented by an intercept
and 21 coefficients.

The total-intensity priors have mean/standard deviation `0.10/0.05` for
Halpha+[NII] and [OIII], and `0.05/0.025` for other features. The independent
[OII] and [SII] component priors allocate their means in blue-to-red ratios
`1:1.5` and `1.4:1`, preserving each feature's total mean and variance.
These prior allocations are distinct from the physical constraints.

The default redshift spacing is `0.001` on `(0, 4)`, with a scaled Beta(3,3)
prior. Five midpoint nodes integrate over a Uniform(1,3) width prior.
Free-feature wavelengths use spacing `0.000375` micrometers on observed support.
Prior model probabilities are `MB=0.7`, `MF=0.1`, `MD=0.1`, `MZ=0.1`.
The detection cutoff is `0.9973`; the default conditional HPD probability is
`2*Phi(3)-1`, approximately 99.73%.

Background options include `background_bases_by_filter` (counts before adding
boundary knots), `boundary_knot_cells` (default `5`; `None` disables them),
and `extra_interior_knots_by_filter`. The selected settings are carried by
`setup.hyperparams`. Numerical grids and prior settings should be varied
explicitly when assessing sensitivity.

## Plot and check the fit

```python
meldz.use_plot_style()
fig, ax = meldz.plot_fitted_spectrum(data, result, setup.hyperparams)
fig, axes = meldz.plot_redshift_summary(result)
```

These plots are conditional on `MZ`. For a predictive check, select the component
explicitly or use `component="modal"` for the model with the greatest posterior
probability:

```python
draws = meldz.sample_four_model_predictive(
    data.flux.to_numpy(), setup.hyperparams, result,
    component="modal", n_draws=5000, seed=42,
)
```

Predictive sampling currently supports the additive covariance (`cov_case=1`).
Check the effective number of draws before interpreting simulation summaries.
To display pointwise predictive bands and residual diagnostics:

```python
fig, ax = meldz.plot_predictive_spectrum(data, draws)
fig, axes = meldz.plot_residual_diagnostics(data, draws)
```

The plotting helpers handle labels, legends, HPD shading, and wavelength gaps.
`use_plot_style()` applies the paper's fonts and axes style to the current
Matplotlib session. Returned figures and axes remain available for customization.

## Parallel fitting

The examples use `n_jobs=1` so they also run inside notebooks. For parallel
fitting from a Python script, place the call inside a main guard and set
`blas_threads=1` to avoid overlapping numerical-library threads:

```python
if __name__ == "__main__":
    # Prepare data and setup here, then call:
    result = meldz.fit(
        data.flux.to_numpy(), setup.hyperparams,
        setup.zeta_grid, setup.delta_grid,
        delta_prior_weights=setup.delta_prior_weights,
        zeta_resolution=setup.zeta_resolution,
        n_jobs=4, blas_threads=1,
    )
```

Runtime depends on the spectrum, grids, numerical libraries, and hardware.
