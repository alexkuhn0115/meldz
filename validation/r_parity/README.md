# R Parity Validation

This directory contains the legacy validation harness used to check the Python
implementation against frozen outputs from the original R manuscript code. It
is intended for development and auditing, not ordinary MELDz use.

Contents:

- `fixtures/`: frozen three-spectrum R parity fixtures.
- `tests/`: fast and slow parity suites.
- `scripts/`: reproducible-example, posterior-plot, and benchmark scripts that
  operate on the frozen fixtures.
- `python_reproducible_examples.md`: detailed migration notes and historical
  agreement checks.

Common commands from the repository root:

```bash
python3 validation/r_parity/tests/parity.py
python3 validation/r_parity/scripts/run_reproducible_examples.py --help
```
