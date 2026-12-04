"""Verify that plotting helpers preserve the predictive summaries' meaning."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import meldz


class PredictivePlotSummaryTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "wavelength": [1.1, 1.2, 1.8, 1.9],
            "flux": [3.0, 8.0, 5.0, 2.0],
            "filter": ["F115W", "F115W", "F200W", "F200W"],
        }, index=[10, 20, 30, 40])
        self.draws = {
            "m": np.array([[1., 2., 3., 4.], [3., 4., 5., 6.]]),
            "predictive_sd": np.array([1., 2., 4., 2.]),
            "y_tilde": np.array([[1., 2., 3., 4.], [3., 4., 5., 6.], [5., 6., 7., 8.]]),
            "component": "MZ",
        }

    def tearDown(self):
        plt.close("all")

    def test_residuals_use_mean_fit_and_observation_sd(self):
        _, axes = meldz.plot_residual_diagnostics(self.data, self.draws)
        expected = np.array([1., 2.5, .25, -1.5])
        np.testing.assert_allclose(axes[0].lines[0].get_ydata(), expected[:2])
        np.testing.assert_allclose(axes[0].lines[1].get_ydata(), expected[2:])
        np.testing.assert_allclose(axes[1].lines[0].get_ydata(), np.sort(expected))

    def test_predictive_curve_is_median_of_replicates_not_mean_fit(self):
        _, ax = meldz.plot_predictive_spectrum(self.data, self.draws)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [3., 4.])
        np.testing.assert_allclose(ax.lines[1].get_ydata(), [5., 6.])
        # Neither segment bridges the unobserved wavelength interval.
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [1.1, 1.2])
        np.testing.assert_allclose(ax.lines[1].get_xdata(), [1.8, 1.9])


if __name__ == "__main__":
    unittest.main()
