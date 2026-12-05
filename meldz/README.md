# Source structure

Start with `fit_four_models` in [model_comparison.py](model_comparison.py)
to follow the fitting workflow. The public entry point `meldz.fit` refers to
this function.

| Module | Purpose |
| --- | --- |
| [model_comparison.py](model_comparison.py) | Main four-model fitter. |
| [presets.py](presets.py) | JWST/NIRISS model configuration and defaults. |
| [model.py](model.py) | Likelihood calculations, analytic marginalization, grid integration, and posterior sampling. |
| [io.py](io.py) | Spectrum readers and batch preparation. |
| [plotting.py](plotting.py) | Spectrum, posterior, and diagnostic plots. |
| [diagnostics.py](diagnostics.py) | Predictive sampling and fit checks. |
| [quadrature.py](quadrature.py) | Integration nodes and weights. |
| [__init__.py](__init__.py) | Public API exports. |
