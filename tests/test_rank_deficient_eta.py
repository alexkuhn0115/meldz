import unittest
from unittest.mock import patch

import numpy as np

from meldz.model import _solve_eta_posterior, truncated_mvn_mean


class RankDeficientEtaTests(unittest.TestCase):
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
