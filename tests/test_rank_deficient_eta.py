from fixture_helpers import load_hyperparams_from_fixture

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from meldz.model import (
    _solve_eta_posterior,
    _whiten_eta_system,
    compute_alt_loge_point,
    compute_null_model,
    compute_phi_matrix,
    get_active,
    truncated_mvn_mean,
)


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "spec_00033"
)


class RankDeficientEtaTests(unittest.TestCase):
    def test_alternative_posterior_mean_matches_direct_gls_expression(self):
        hyperparams, _ = load_hyperparams_from_fixture(FIXTURE)
        y = pd.read_csv(FIXTURE / "data.csv")["flux"].to_numpy(float)
        sigma2 = 0.885860422485822
        zeta = 1.869
        delta = 1.0
        null_model = compute_null_model(y, hyperparams, sigma2, cov_case=1)

        result = compute_alt_loge_point(
            y,
            hyperparams,
            zeta,
            delta,
            null_model,
            sigma2,
        )

        design = (
            null_model["M_X_perp"]
            @ null_model["M_ones"]
            @ compute_phi_matrix(zeta, delta, hyperparams)
        )
        residual = (
            y
            - null_model["alpha_ls"]
            - null_model["X_perp"] @ null_model["beta_ls"]
        )
        inverse_variance = null_model["C_inv_diag"]
        active = get_active(
            hyperparams.lambdas,
            np.array([zeta]),
            hyperparams,
        )["active"].ravel() == 1
        prior_location = hyperparams.a2_vec[active]
        prior_precision = 1.0 / hyperparams.b2_vec[active] ** 2
        likelihood_precision = design.T @ (inverse_variance[:, None] * design)
        posterior_precision = likelihood_precision + np.diag(prior_precision)
        posterior_rhs = (
            design.T @ (inverse_variance * residual)
            + prior_precision * prior_location
        )
        expected = np.linalg.solve(posterior_precision, posterior_rhs)

        np.testing.assert_allclose(result["mean_post"], expected, rtol=1e-11)

    def test_whitened_eta_system_matches_direct_gls_normal_equations(self):
        design = np.array(
            [
                [1.0, -0.5],
                [0.25, 2.0],
                [-1.5, 0.75],
                [0.5, 1.25],
            ]
        )
        residual = np.array([2.0, -1.0, 0.5, 3.0])
        inverse_variance = np.array([0.25, 1.0, 4.0, 9.0])

        weighted_design, weighted_response = _whiten_eta_system(
            design,
            residual,
            inverse_variance,
        )

        np.testing.assert_allclose(
            weighted_design.T @ weighted_design,
            design.T @ (inverse_variance[:, None] * design),
        )
        np.testing.assert_allclose(
            weighted_design.T @ weighted_response,
            design.T @ (inverse_variance * residual),
        )

    def test_whitened_eta_response_is_not_weighted_by_precision_twice(self):
        design = np.array([[1.0], [2.0], [-0.5]])
        residual = np.array([3.0, -1.0, 2.0])
        inverse_variance = np.array([0.2, 2.0, 5.0])

        weighted_design, weighted_response = _whiten_eta_system(
            design,
            residual,
            inverse_variance,
        )
        likelihood_rhs = weighted_design.T @ weighted_response
        doubly_weighted_rhs = design.T @ (inverse_variance**2 * residual)

        np.testing.assert_allclose(
            likelihood_rhs,
            design.T @ (inverse_variance * residual),
        )
        self.assertFalse(np.allclose(likelihood_rhs, doubly_weighted_rhs))

    def test_proper_prior_regularizes_collinear_line_profiles(self):
        weighted_design = np.array(
            [
                [1.0, 1.0],
                [2.0, 2.0],
                [3.0, 3.0],
            ]
        )
        weighted_response = np.array([1.0, 2.0, 3.0])
        prior_location = np.array([0.04, 0.04])
        prior_scale = np.array([0.03, 0.03])

        eta_ls, posterior_cov, posterior_mean = _solve_eta_posterior(
            weighted_design,
            weighted_response,
            prior_location,
            prior_scale,
        )

        np.testing.assert_allclose(eta_ls, [0.5, 0.5])
        self.assertTrue(np.isfinite(posterior_cov).all())
        self.assertTrue(np.isfinite(posterior_mean).all())

        likelihood_precision = weighted_design.T @ weighted_design
        likelihood_rhs = weighted_design.T @ weighted_response
        prior_precision = 1.0 / prior_scale**2
        posterior_precision = likelihood_precision + np.diag(prior_precision)
        posterior_rhs = likelihood_rhs + prior_precision * prior_location
        np.testing.assert_allclose(
            posterior_precision @ posterior_mean,
            posterior_rhs,
        )
        np.testing.assert_allclose(
            posterior_precision @ posterior_cov,
            np.eye(2),
            atol=1.0e-14,
        )

    @patch(
        "meldz.model.mvn_upper_orthant_mean_analytic_gradient",
        return_value=np.array([0.25]),
    )
    @patch(
        "meldz.model.mvn_upper_orthant_mean",
        return_value=np.array([0.50]),
    )
    @patch(
        "meldz.model.rpy2_tmvtnorm_upper_orthant_mean",
        return_value=np.array([0.75]),
    )
    @patch(
        "meldz.model.truncnorm_package_upper_orthant_mean",
        return_value=np.array([np.nan]),
    )
    def test_auto_backend_rejects_nonfinite_moments_and_falls_back(
        self,
        _truncnorm,
        _rpy2,
        _finite_difference,
        _analytic,
    ):
        result, backend = truncated_mvn_mean(
            mean=np.array([0.0]),
            cov=np.array([[1.0]]),
            lower=np.array([0.0]),
            backend="auto",
        )

        np.testing.assert_allclose(result, [0.25])
        self.assertEqual(backend, "analytic-gradient")
        _rpy2.assert_not_called()
        _finite_difference.assert_not_called()


if __name__ == "__main__":
    unittest.main()
