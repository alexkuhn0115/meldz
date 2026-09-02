import unittest

import numpy as np

import meldz
from meldz.diagnostics import (
    residual_discrepancies,
    sample_model_posterior_predictive,
    summarize_posterior_predictive,
)
from meldz.model import normal_pdf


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


class PosteriorPredictiveSamplerTest(unittest.TestCase):
    @staticmethod
    def make_fit():
        wavelengths = np.linspace(0.9, 1.1, 31)
        hyperparams = meldz.Hyperparams(
            lambdas=wavelengths,
            err=np.full(wavelengths.size, 0.1),
            lab=np.array([1.0]),
            lines=["Line"],
            eta_fac=np.array([0.0]),
            eta_parent_ind=np.array([0]),
            lab_free_ind=np.array([1]),
            lab_fix_ind=np.array([], dtype=int),
            n_bases=4,
            degree=1,
            zmin=0.0,
            zmax=0.1,
            lower=0.9,
            upper=1.1,
            missing_intervals=np.empty((0, 2)),
            a0=0.0,
            b0=1.0,
            a1=0.0,
            b1=1.0,
            a4=1.0,
            b4=1.0,
            a2_vec=np.array([0.2]),
            b2_vec=np.array([0.1]),
            minimum_ratio_constraints=tuple(),
        )
        zeta_grid = np.array([0.0, 0.02])
        delta_grid = np.array([1.5, 2.0])
        width = np.median(np.diff(wavelengths)) * 2.0
        y = 0.25 * normal_pdf(wavelengths, 1.0, width)
        fit = meldz.fit(
            y,
            hyperparams,
            zeta_grid,
            delta_grid,
            sigma2=0.04,
            zeta_resolution=0.02,
            n_jobs=1,
        )
        return y, hyperparams, fit, delta_grid

    def test_null_sampler_has_expected_shapes_and_is_reproducible(self):
        y, hyperparams, fit, _delta_grid = self.make_fit()

        left = sample_model_posterior_predictive(
            y,
            hyperparams,
            fit,
            model="M0",
            n_draws=12,
            seed=19,
        )
        right = sample_model_posterior_predictive(
            y,
            hyperparams,
            fit,
            model="M0",
            n_draws=12,
            seed=19,
        )

        self.assertEqual(left["m"].shape, (12, y.size))
        self.assertEqual(left["y_tilde"].shape, (12, y.size))
        np.testing.assert_allclose(left["y_tilde"], right["y_tilde"])
        self.assertEqual(left["model"], "M0")

    def test_alternative_sampler_accepts_full_and_reconstructed_fit(self):
        y, hyperparams, fit, delta_grid = self.make_fit()

        full = sample_model_posterior_predictive(
            y,
            hyperparams,
            fit,
            model="M1",
            n_draws=16,
            seed=23,
        )
        reconstructed = {
            "log_BF": fit["log_BF"],
            "sigma2": fit["sigma2"],
            "zeta_posterior": fit["zeta_posterior"],
        }
        marginal = sample_model_posterior_predictive(
            y,
            hyperparams,
            reconstructed,
            model="M1",
            n_draws=16,
            seed=23,
            delta_grid=delta_grid,
        )

        self.assertEqual(full["m"].shape, (16, y.size))
        self.assertEqual(marginal["m"].shape, (16, y.size))
        self.assertTrue(
            np.isin(marginal["zeta"], fit["zeta_posterior"]["zeta"]).all()
        )
        self.assertTrue(np.isin(marginal["delta"], delta_grid).all())

    def test_full_alternative_path_preserves_existing_sampler_draws(self):
        y, hyperparams, fit, _delta_grid = self.make_fit()

        historical = meldz.sample_posterior_predictive(
            y,
            hyperparams,
            fit,
            n=10,
            seed=29,
        )
        diagnostic = sample_model_posterior_predictive(
            y,
            hyperparams,
            fit,
            model="M1",
            n_draws=10,
            seed=29,
        )

        for key in ("y_tilde", "m", "alpha", "beta", "zeta", "delta"):
            np.testing.assert_allclose(diagnostic[key], historical[key])


if __name__ == "__main__":
    unittest.main()
