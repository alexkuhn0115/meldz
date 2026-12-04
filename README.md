# MELDz

**MELDz** is a Python package for Bayesian emission-line detection and galaxy
redshift inference from slitless spectra. It assesses whether a spectrum supports
multiple emission lines at a common redshift or is better explained by background
variation, an isolated contaminant, or a localized dip. It provides posterior model
probabilities and redshift uncertainty summaries that retain competing redshift
interpretations.

The method is described in
[*Bayesian emission-line detection and galaxy redshift estimation for large-scale
surveys*](https://arxiv.org/abs/2603.24715).

The current implementation focuses on extracted one-dimensional spectra from
JWST/NIRISS. For questions or interest in adapting MELDz to other datasets or
instruments, please contact [Alex Kuhn](mailto:kuhn0218@umn.edu). Suggestions and
contributions are welcome.

## Installation

Python 3.11 or later is required. To install from this repository:

```sh
git clone https://github.com/alexkuhn0115/meldz.git
cd meldz
python -m pip install -e ".[plots,parallel]"
```

## Getting started

The repository includes a [synthetic FITS spectrum](examples/data/synthetic.spec1D.fits)
so you can try the complete workflow without downloading observational data.
Run this example from the repository directory:

```python
import meldz

spectrum = meldz.read_grizli_spec1d(
    "examples/data/synthetic.spec1D.fits", object_id="synthetic"
)
setup = meldz.build_jwst_setup(spectrum)
result = meldz.fit(
    spectrum.flux.to_numpy(),
    setup.hyperparams,
    zeta_grid=setup.zeta_grid,
    delta_grid=setup.delta_grid,
    delta_prior_weights=setup.delta_prior_weights,
    zeta_resolution=setup.zeta_resolution,
    n_jobs=1,
)

print(result["model_probabilities"])
print("Emission-line detection:", result["detected"])
print("Conditional MAP redshift:", result["zeta_hat"])
print(result["hpd_set"])
```

`meldz.fit` compares four models:

| Model | Explanation |
| --- | --- |
| `MB` | Background variation alone |
| `MF` | Background plus an isolated positive feature |
| `MD` | Background plus a localized dip |
| `MZ` | Background plus emission lines sharing a common redshift |

Detection is based on the posterior probability of `MZ`. Redshift estimates,
posterior distributions, and highest posterior density (HPD) sets are conditional
on `MZ`; they describe the possible redshifts if the emission-line explanation
applies. The default reporting rule requires `p(MZ) > 0.9973`.

## Documentation

- [Single-spectrum walkthrough](examples/jwst_single_spectrum_walkthrough.ipynb):
  load the synthetic FITS spectrum, fit all four models, and inspect model
  probabilities, redshift uncertainty, fitted spectra, and predictive checks.
- [JWST/NIRISS workflow](docs/jwst_workflow.md): input preparation, configuration,
  outputs, and parallel fitting.
- [Synthetic example provenance](examples/data/README.md).

## Citation

If you use MELDz in your research, please cite the
[method paper](https://arxiv.org/abs/2603.24715).

## License

MELDz is released under the [MIT license](LICENSE).
