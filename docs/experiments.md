# Experiments

The `experiments/` directory contains research scripts for sampler comparisons
and model extensions. These scripts are useful for comparing grid integration,
dynesty, SMC, and future Pigeons.jl workflows, but they are not part of the
stable public API.

## Sampler Comparisons

Install the optional experiment dependencies before running these scripts:

```bash
python3 -m pip install -e ".[experiments]"
```

The current scripts under `experiments/sampler_comparisons/` include:

- dynesty smoke tests for marginalized-eta targets;
- dynesty smoke tests for explicit-eta targets;
- fixed-active-set dynesty partition experiments;
- selected-point eta marginalization checks;
- reduced-grid sigma2 integration checks.

These scripts were built to support method comparison and reviewer-facing
experiments. They are intentionally separate from the stable `meldz` namespace.

## Stability

Experiment scripts may change as the methodological comparison evolves. Stable
user-facing functions should be imported from `meldz`, not from `experiments`.

When an experimental idea becomes part of the supported package workflow, it
should move into `meldz/` with tests and documentation.
