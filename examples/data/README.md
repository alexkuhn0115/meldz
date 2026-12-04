# Synthetic spectra

These three JWST/NIRISS-style FITS files are provided for the MELDz walkthrough.
They contain synthetic fluxes, not observed galaxy spectra. Each has 245
measurements across F115W, F150W, and F200W.

| File | Example | Generating redshift | Random seed |
| --- | --- | --- | --- |
| `synthetic_clear.spec1D.fits` | Clear emission-line detection | 1.8707 | 20261204 |
| `synthetic_ambiguous.spec1D.fits` | Two plausible line-pair identifications | 1.5312 | 20261205 |
| `synthetic_feature.spec1D.fits` | Isolated positive feature | None | 20261206 |

The clear and ambiguous generating means are continuum-plus-emission-line
fits using the Grizli FSPS continua and emission-line complexes from the
paper's template-fit parametric-bootstrap study. Independent Gaussian noise
is added with standard deviations equal to `sqrt(3)` times the reference
measurement errors, as in that study. The ambiguous example multiplies those
standard deviations by a further factor of 1.25. Its noise realization was
chosen to illustrate separated redshift interpretations, rather than to
represent a random performance test.

The isolated-feature example uses the clear example's generating continuum
plus one positive Gaussian feature at 1.437 micrometers, with standard deviation
0.01 micrometers and peak height 8 on the reader's scaled flux units. It uses
the clear example's error scales and an independent Gaussian noise realization.
It has no generating emission-line redshift.

The files contain synthetic fluxes, generating-model values, wavelength
coordinates, and error scales; source identifiers and sky coordinates are
omitted. Neither the underlying observed fluxes nor the template library
is distributed here.

Each filter extension contains the reader's input columns `wave`, `flux`,
`ferr`, `contam`, and `npix`, together with `model_flux` and `continuum` for
checking the simulation. Wavelengths are in angstroms and flux values are in
`erg s^-1 cm^-2 angstrom^-1`. The simulated error scales are already included
in `ferr`; `contam` is zero and `npix=1` marks each valid simulated sample.
The primary header records the random seed and, for the two emission-line
examples, the true redshift.

To regenerate a file's synthetic fluxes, concatenate each filter's
`model_flux` and `ferr` in F115W, F150W, F200W order and compute
`model_flux + numpy.random.default_rng(seed).normal(size=245) * ferr`,
using that file's `SIMSEED` header value.

Generating templates: [Grizli](https://github.com/gbrammer/grizli)
(Brammer and Matharu, 2021). Grizli is distributed under the MIT license.
