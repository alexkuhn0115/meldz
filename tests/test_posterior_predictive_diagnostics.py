import unittest

import numpy as np

from meldz.diagnostics import (
    residual_discrepancies,
    summarize_posterior_predictive,
)


class ResidualDiscrepancyTest(unittest.TestCase):
    def test_uses_absolute_max_and_nonrecentered_median_absolute_residual(self):
        residuals = np.array(
            [
                [-4.0, 1.0, 2.0],
                [5.0, 5.0, 5.0],
            ]
        )

        result = residual_discrepancies(residuals)

        np.testing.assert_allclose(result["mse"], [7.0, 25.0])
        np.testing.assert_allclose(result["max"], [4.0, 5.0])
        np.testing.assert_allclose(result["mad"], [2.0, 5.0])


class PosteriorPredictiveSummaryTest(unittest.TestCase):
    def test_computes_global_and_two_sided_local_p_values(self):
        y = np.array([2.0, -2.0, 0.0])
        means = np.zeros((2, 3))
        replicated = np.array([[3.0, 1.0, 0.0], [1.0, -3.0, 0.0]])

        result = summarize_posterior_predictive(
            y,
            means,
            replicated,
            predictive_sd=np.ones(3),
            wavelengths=np.array([1.0, 1.1, 1.2]),
            segment_labels=np.array(["F115W", "F115W", "F115W"]),
        )

        np.testing.assert_allclose(
            result["wavelength"]["local_ppp"],
            [0.5, 0.5, 1.0],
        )
        self.assertEqual(result["summary"]["n_draws"], 2)

    def test_low_p_run_resets_at_filter_boundary(self):
        y = np.full(8, 10.0)
        means = np.zeros((2, 8))
        replicated = np.zeros((2, 8))
        segments = np.array(["F115W"] * 4 + ["F150W"] * 4)

        result = summarize_posterior_predictive(
            y,
            means,
            replicated,
            predictive_sd=np.ones(8),
            wavelengths=np.arange(8.0),
            segment_labels=segments,
            local_threshold=0.05,
            required_run_length=5,
        )

        self.assertEqual(result["summary"]["longest_low_ppp_run"], 4)
        self.assertFalse(result["summary"]["poor_fit"])


if __name__ == "__main__":
    unittest.main()
