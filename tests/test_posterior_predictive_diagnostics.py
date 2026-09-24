import unittest

import numpy as np
import pandas as pd

import meldz
from meldz.diagnostics import (
    fit_and_check,
    posterior_predictive_check,
    residual_discrepancies,
    sample_model_posterior_predictive,
    summarize_posterior_predictive,
)
from meldz.model import normal_pdf
from meldz.plotting import plot_posterior_predictive_diagnostics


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

    def test_low_p_run_resets_at_wavelength_gap_without_labels(self):
        y = np.full(8, 10.0)
        means = np.zeros((2, 8))
        replicated = np.zeros((2, 8))
        wavelengths = np.array([1.00, 1.01, 1.02, 1.03, 1.50, 1.51, 1.52, 1.53])

        result = summarize_posterior_predictive(
            y,
            means,
            replicated,
            predictive_sd=np.ones(8),
            wavelengths=wavelengths,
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
            delta_prior_weights=np.array([0.8, 0.2]),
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

    def test_model_specific_fit_uses_each_models_variance_for_prediction(self):
        y, hyperparams, fit, _delta_grid = self.make_fit()
        fit = dict(fit)
        fit["sigma2_alt"] = 0.04
        fit["sigma2_null"] = 0.64
        fit["sigma2_convention"] = "model_specific"

        null_draws = sample_model_posterior_predictive(
            y,
            hyperparams,
            fit,
            model="M0",
            n_draws=4,
            seed=19,
        )
        alt_draws = sample_model_posterior_predictive(
            y,
            hyperparams,
            fit,
            model="M1",
            n_draws=4,
            seed=19,
        )

        np.testing.assert_allclose(
            null_draws["predictive_sd"],
            np.sqrt(hyperparams.err**2 + 0.64),
        )
        np.testing.assert_allclose(
            alt_draws["predictive_sd"],
            np.sqrt(hyperparams.err**2 + 0.04),
        )

    def test_alternative_sampler_accepts_full_and_reconstructed_fit(self):
        y, hyperparams, fit, delta_grid = self.make_fit()

        np.testing.assert_allclose(fit["delta_grid"], delta_grid)
        np.testing.assert_allclose(fit["delta_prior_weights"], [0.8, 0.2])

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
            delta_prior_weights=np.array([0.8, 0.2]),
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

    def test_relaxed_eta_ess_policy_reports_sampling_quality(self):
        y, hyperparams, fit, delta_grid = self.make_fit()

        diagnostic = posterior_predictive_check(
            y,
            hyperparams,
            fit,
            model="M1",
            n_draws=10,
            seed=29,
            delta_grid=delta_grid,
            require_full_eta_ess=False,
        )

        self.assertEqual(diagnostic["summary"]["eta_raw_draws"], 10)
        self.assertTrue(diagnostic["summary"]["eta_ess_requirement_met"])

    def test_diagnostic_sampler_rejects_unsupported_covariance_cases(self):
        y, hyperparams, fit, _delta_grid = self.make_fit()

        with self.assertRaisesRegex(ValueError, "only cov_case=1"):
            sample_model_posterior_predictive(
                y,
                hyperparams,
                fit,
                model="M1",
                n_draws=4,
                seed=31,
                cov_case=2,
            )


class PosteriorPredictiveApiTest(unittest.TestCase):
    def test_public_package_exports_diagnostic_api(self):
        self.assertIs(meldz.fit_and_check, fit_and_check)
        self.assertIs(meldz.posterior_predictive_check, posterior_predictive_check)
        self.assertIs(meldz.residual_discrepancies, residual_discrepancies)
        self.assertIs(
            meldz.summarize_posterior_predictive,
            summarize_posterior_predictive,
        )
        self.assertIs(
            meldz.plot_posterior_predictive_diagnostics,
            plot_posterior_predictive_diagnostics,
        )

    def test_selected_model_routes_at_log_nine_without_changing_fit(self):
        y, hyperparams, fit, delta_grid = PosteriorPredictiveSamplerTest.make_fit()
        threshold_fit = dict(fit)
        threshold_fit.pop("structured_detected", None)
        threshold_fit["log_BF"] = float(np.log(9.0))
        original_log_bf = threshold_fit["log_BF"]

        alternative = posterior_predictive_check(
            y,
            hyperparams,
            threshold_fit,
            n_draws=4,
            seed=31,
            delta_grid=delta_grid,
        )
        below_fit = dict(threshold_fit)
        below_fit["log_BF"] = float(np.log(9.0) - 1.0e-12)
        null = posterior_predictive_check(
            y,
            hyperparams,
            below_fit,
            n_draws=4,
            seed=31,
            delta_grid=delta_grid,
        )

        self.assertEqual(alternative["summary"]["selected_model"], "M1")
        self.assertEqual(null["summary"]["selected_model"], "M0")
        self.assertGreaterEqual(alternative["summary"]["eta_effective_draws"], 4)
        self.assertEqual(null["summary"]["eta_effective_draws"], 4.0)
        self.assertEqual(threshold_fit["log_BF"], original_log_bf)

    def test_composite_decision_overrides_large_smooth_only_bayes_factor(self):
        y, hyperparams, fit, delta_grid = PosteriorPredictiveSamplerTest.make_fit()
        composite_null = dict(fit)
        composite_null["structured_detected"] = False
        composite_null["log_BF"] = 1000.0

        result = posterior_predictive_check(
            y,
            hyperparams,
            composite_null,
            n_draws=4,
            seed=31,
            delta_grid=delta_grid,
        )

        self.assertEqual(result["summary"]["selected_model"], "M0")

    def test_explicit_model_override_and_metadata(self):
        y, hyperparams, fit, delta_grid = PosteriorPredictiveSamplerTest.make_fit()

        result = posterior_predictive_check(
            y,
            hyperparams,
            fit,
            model="M0",
            n_draws=5,
            seed=37,
            delta_grid=delta_grid,
            segment_labels=np.array(["one"] * y.size),
        )

        self.assertEqual(result["summary"]["selected_model"], "M0")
        self.assertEqual(result["summary"]["n_draws"], 5)
        self.assertEqual(result["summary"]["seed"], 37)
        self.assertEqual(len(result["wavelength"]), y.size)

    def test_fit_and_check_returns_both_results(self):
        y, hyperparams, _fit, delta_grid = PosteriorPredictiveSamplerTest.make_fit()

        result = fit_and_check(
            y,
            hyperparams,
            np.array([0.0, 0.02]),
            delta_grid,
            sigma2=0.04,
            zeta_resolution=0.02,
            n_jobs=1,
            n_ppc_draws=4,
            ppc_seed=41,
        )

        self.assertIn("log_BF", result["fit"])
        self.assertEqual(result["diagnostics"]["summary"]["n_draws"], 4)

    def test_fit_and_check_exposes_relaxed_eta_ess_policy(self):
        y, hyperparams, _fit, delta_grid = PosteriorPredictiveSamplerTest.make_fit()

        result = fit_and_check(
            y,
            hyperparams,
            np.array([0.0, 0.02]),
            delta_grid,
            sigma2=0.04,
            zeta_resolution=0.02,
            n_jobs=1,
            n_ppc_draws=4,
            ppc_seed=41,
            ppc_require_full_eta_ess=False,
        )

        self.assertEqual(result["diagnostics"]["summary"]["eta_raw_draws"], 4)


class PosteriorPredictivePlotTest(unittest.TestCase):
    def test_plot_uses_three_panels_and_does_not_bridge_segments(self):
        frame = pd.DataFrame(
            {
                "segment": ["F115W"] * 3 + ["F150W"] * 3,
                "wavelength": [1.0, 1.1, 1.2, 1.5, 1.6, 1.7],
                "flux": [0.0, 1.0, 0.0, 0.0, -1.0, 0.0],
                "predictive_median": [0.1, 0.8, 0.1, -0.1, -0.8, -0.1],
                "predictive_lower": [-0.5] * 6,
                "predictive_upper": [0.5] * 6,
                "standardized_residual": [0.2, 0.4, -0.2, 0.1, -0.3, 0.2],
                "local_ppp": [0.5, 0.2, 0.7, 0.4, 0.03, 0.6],
            }
        )

        figure, axes = plot_posterior_predictive_diagnostics(frame)

        self.assertEqual(len(axes), 3)
        predictive_lines = [
            line
            for line in axes[0].lines
            if line.get_label() == "predictive median"
        ]
        self.assertEqual(len(predictive_lines), 2)
        self.assertTrue(
            all(np.ptp(line.get_xdata()) <= 0.21 for line in predictive_lines)
        )
        import matplotlib.pyplot as plt

        plt.close(figure)

    def test_plot_uses_requested_local_threshold(self):
        frame = pd.DataFrame(
            {
                "segment": ["F115W", "F115W"],
                "wavelength": [1.0, 1.1],
                "flux": [0.0, 0.0],
                "predictive_median": [0.0, 0.0],
                "predictive_lower": [-0.5, -0.5],
                "predictive_upper": [0.5, 0.5],
                "standardized_residual": [0.0, 0.0],
                "local_ppp": [0.1, 0.3],
            }
        )

        figure, axes = plot_posterior_predictive_diagnostics(
            frame,
            local_threshold=0.2,
        )

        threshold_lines = [
            line
            for line in axes[2].lines
            if line.get_color() == "tab:red"
        ]
        self.assertEqual(len(threshold_lines), 1)
        np.testing.assert_allclose(threshold_lines[0].get_ydata(), [0.2, 0.2])
        import matplotlib.pyplot as plt

        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
