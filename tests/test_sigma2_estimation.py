from dataclasses import replace
from pathlib import Path
import unittest

import pandas as pd

from meldz.model import estimate_sigma2, load_hyperparams_from_fixture


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "r_parity"
    / "fixtures"
    / "spec_00033"
)


class Sigma2EstimationTests(unittest.TestCase):
    def test_heteroskedastic_fixture_uses_single_gls_weighting(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)

        sigma2 = estimate_sigma2(y, hyperparams, cov_case=1)

        self.assertAlmostEqual(sigma2, 0.8314499821, places=5)

    def test_low_scale_spectrum_can_estimate_sigma2_below_legacy_floor(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)
        scale = 0.1
        scaled_hyperparams = replace(hyperparams, err=scale * hyperparams.err)

        sigma2 = estimate_sigma2(scale * y, scaled_hyperparams, cov_case=1)

        self.assertGreaterEqual(sigma2, 0.0)
        self.assertLess(sigma2, 0.2)


if __name__ == "__main__":
    unittest.main()
