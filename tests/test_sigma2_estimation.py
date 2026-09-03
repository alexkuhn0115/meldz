from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from meldz.model import (
    compute_null_model,
    estimate_sigma2,
    load_hyperparams_from_fixture,
    make_alt_context,
)


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "r_parity"
    / "fixtures"
    / "spec_00033"
)


class Sigma2EstimationTests(unittest.TestCase):
    def test_alternative_context_reuses_requested_multiplicative_covariance(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)
        sigma2 = 2.5
        null_model = compute_null_model(y, hyperparams, sigma2, cov_case=2)

        context = make_alt_context(y, hyperparams, null_model, sigma2)

        expected = (
            hyperparams.b0**2 * (null_model["ones"] @ null_model["ones"].T)
            + hyperparams.b1**2
            * (null_model["X_perp"] @ null_model["X_perp"].T)
            + np.diag(null_model["C_diag"])
        )
        np.testing.assert_allclose(context["Sigma_star_base"], expected)

    def test_multiplicative_sigma2_respects_reported_variance_floor(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = 0.1 * pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)

        sigma2 = estimate_sigma2(
            y,
            hyperparams,
            cov_case=2,
            sigma2_lower_bound=1.0,
        )

        self.assertAlmostEqual(sigma2, 1.0, places=10)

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
