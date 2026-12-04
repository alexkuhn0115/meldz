# Synthetic spectrum

`synthetic.spec1D.fits` is a synthetic JWST/NIRISS-style spectrum with 245
measurements across F115W, F150W, and F200W. It is provided for the MELDz
walkthrough, rather than as an observed galaxy spectrum.

The generating mean is a continuum-plus-emission-line template fit at redshift
1.8707, using the Grizli FSPS continua and emission-line complexes used in the
paper's template-fit parametric-bootstrap study. Independent Gaussian noise
is added with standard deviations equal to `sqrt(3)` times the reference
measurement errors, as in that study. This example uses NumPy's
`default_rng(20261204)` for a fresh noise realization.

The file contains only synthetic fluxes, generating-model values, wavelength
coordinates, and error scales; source identifiers and sky coordinates are omitted.
It does not distribute the underlying observed fluxes or the template library.

Each filter extension contains the reader's input columns `wave`, `flux`,
`ferr`, `contam`, and `npix`, together with `model_flux` and `continuum` for
checking the simulation. Wavelengths are in angstroms and flux values are in
`erg s^-1 cm^-2 angstrom^-1`. The extra variance is already included in `ferr`;
`contam` is zero and `npix=1` marks each valid simulated sample.
The primary header records the true redshift and random seed.

To reproduce the synthetic fluxes directly, concatenate each filter's
`model_flux` and `ferr` in F115W, F150W, F200W order and compute
`model_flux + numpy.random.default_rng(20261204).normal(size=245) * ferr`.

Generating templates: [Grizli](https://github.com/gbrammer/grizli)
(Brammer and Matharu, 2021). Grizli is distributed under the MIT license.
