from fixture_helpers import load_hyperparams_from_fixture

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from meldz.model import (
    compute_null_model,
    estimate_null_sigma2,
    estimate_sigma2,
    fit_linedet_grid,
    make_alt_context,
)


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "spec_00033"
)


class Sigma2EstimationTests(unittest.TestCase):
    def test_null_sigma2_fixture_regression(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)

        self.assertAlmostEqual(
            estimate_null_sigma2(y, hyperparams),
            3.128213673565359,
            places=8,
        )

    def test_fit_estimates_model_specific_variances_by_default(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)

        with (
            patch("meldz.model.estimate_sigma2", return_value=0.4) as alt_estimator,
            patch(
                "meldz.model.estimate_null_sigma2", return_value=0.7
            ) as null_estimator,
        ):
            fit = fit_linedet_grid(
                y,
                hyperparams,
                zeta_grid=np.array([1.0]),
                delta_grid=np.array([2.0]),
            )

        alt_estimator.assert_called_once()
        null_estimator.assert_called_once()
        self.assertEqual(fit["sigma2"], 0.4)
        self.assertEqual(fit["sigma2_alt"], 0.4)
        self.assertEqual(fit["sigma2_null"], 0.7)
        self.assertEqual(fit["sigma2_convention"], "model_specific")

    def test_fit_retains_explicit_shared_m1_variance_convention(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)

        with (
            patch("meldz.model.estimate_sigma2", return_value=0.4),
            patch("meldz.model.estimate_null_sigma2") as null_estimator,
        ):
            fit = fit_linedet_grid(
                y,
                hyperparams,
                zeta_grid=np.array([1.0]),
                delta_grid=np.array([2.0]),
                sigma2_convention="shared_m1",
            )

        null_estimator.assert_not_called()
        self.assertEqual(fit["sigma2_alt"], 0.4)
        self.assertEqual(fit["sigma2_null"], 0.4)
        self.assertEqual(fit["sigma2_convention"], "shared_m1")

    def test_explicit_sigma2_is_reused_unless_null_value_is_supplied(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)

        with patch("meldz.model.estimate_null_sigma2") as null_estimator:
            fit = fit_linedet_grid(
                y,
                hyperparams,
                zeta_grid=np.array([1.0]),
                delta_grid=np.array([2.0]),
                sigma2=0.4,
            )

        null_estimator.assert_not_called()
        self.assertEqual(fit["sigma2_alt"], 0.4)
        self.assertEqual(fit["sigma2_null"], 0.4)
        self.assertEqual(fit["sigma2_convention"], "shared_m1")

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

    def test_scalar_estimator_selects_best_redshift_multistart(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)
        starts_seen = []

        def optimizer(objective, x0, method, bounds):
            start_zeta = float(x0[1])
            starts_seen.append((method, start_zeta))
            return SimpleNamespace(
                success=True,
                fun=(start_zeta - 0.75) ** 2,
                x=np.array([0.4, start_zeta, 1.5]),
                message="converged",
            )

        with patch("meldz.model.minimize", side_effect=optimizer):
            sigma2, diagnostics = estimate_sigma2(
                y,
                hyperparams,
                return_diagnostics=True,
            )

        self.assertEqual(sigma2, 0.4)
        self.assertEqual(diagnostics["method"], "L-BFGS-B")
        self.assertEqual(diagnostics["n_starts"], 15)
        self.assertEqual(diagnostics["n_primary_successful_starts"], 15)
        self.assertEqual(diagnostics["n_successful_starts"], 15)
        self.assertEqual(diagnostics["start_zeta"], 0.75)
        self.assertEqual(diagnostics["zeta"], 0.75)
        self.assertEqual(diagnostics["delta"], 1.5)
        self.assertEqual(diagnostics["objective"], 0.0)
        self.assertEqual(
            [start for method, start in starts_seen if method == "L-BFGS-B"],
            list(np.arange(0.25, 4.0, 0.25)),
        )
        self.assertFalse(any(method == "Powell" for method, _ in starts_seen))

    def test_scalar_estimator_uses_powell_only_after_all_primary_starts_fail(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)
        methods_seen = []

        def optimizer(objective, x0, method, bounds):
            methods_seen.append(method)
            if method == "L-BFGS-B":
                return SimpleNamespace(
                    success=False,
                    fun=np.nan,
                    x=np.asarray(x0),
                    message="failed",
                )
            start_zeta = float(x0[1])
            return SimpleNamespace(
                success=True,
                fun=(start_zeta - 1.25) ** 2,
                x=np.array([0.4, start_zeta, 1.5]),
                message="converged",
            )

        with patch("meldz.model.minimize", side_effect=optimizer):
            _, diagnostics = estimate_sigma2(
                y,
                hyperparams,
                return_diagnostics=True,
            )

        self.assertEqual(methods_seen[:15], ["L-BFGS-B"] * 15)
        self.assertEqual(methods_seen[15:], ["Powell"] * 15)
        self.assertEqual(diagnostics["method"], "Powell")
        self.assertEqual(diagnostics["n_primary_successful_starts"], 0)
        self.assertEqual(diagnostics["start_zeta"], 1.25)


if __name__ == "__main__":
    unittest.main()
