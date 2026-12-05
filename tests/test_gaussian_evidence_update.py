from fixture_helpers import load_hyperparams_from_fixture

"""Evidence equivalence and numerical fallback checks for the orthogonal Gaussian update."""
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from meldz import model

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/spec_00033"


class GaussianEvidenceUpdateTests(unittest.TestCase):
    def setUp(self):
        self.hp, _ = load_hyperparams_from_fixture(FIXTURE)
        self.y = pd.read_csv(FIXTURE / "data.csv").flux.to_numpy(float)

    def dense_reference(self, y, hp, sigma2, cov_case):
        null = model.compute_null_model(y, hp, sigma2, cov_case)
        context = model.make_alt_context(y, hp, null, sigma2)
        W = context["M_X_perp_times_M_ones"] @ model.compute_phi_matrix(1.869, 1., hp)
        active = model.get_active(hp.lambdas, np.array([1.869]), hp)["active"].ravel() == 1
        a, b = hp.a2_vec[active], hp.b2_vec[active]
        value = model.log_mvn_density(y, hp.a0 + W @ a,
            context["Sigma_star_base"] + (W * b**2) @ W.T)
        return null, context, value

    def test_gaussian_density_matches_dense_for_all_covariance_cases(self):
        for case in (1, 2, 3, 4):
            with self.subTest(case=case):
                null, context, expected = self.dense_reference(self.y, self.hp, .885860422485822, case)
                result = model.compute_alt_loge_point(self.y, self.hp, 1.869, 1., null, .885860422485822, alt_context=context)
                self.assertAlmostEqual(result["logp_star"], expected, delta=1e-7)
                self.assertEqual(result["gaussian_backend"], "intensity_space")

    def test_fast_path_avoids_observation_sized_density_evaluation(self):
        null, context, _ = self.dense_reference(self.y, self.hp, .885860422485822, 1)
        with patch.object(model, "log_mvn_density", side_effect=AssertionError("dense evaluation")):
            result = model.compute_alt_loge_point(self.y, self.hp, 1.869, 1., null, .885860422485822, alt_context=context)
        self.assertEqual(result["gaussian_backend"], "intensity_space")

    def test_legacy_context_uses_dense_fallback(self):
        null, context, expected = self.dense_reference(self.y, self.hp, .885860422485822, 1)
        context.pop("background_log_density", None)
        result = model.compute_alt_loge_point(self.y, self.hp, 1.869, 1., null, .885860422485822, alt_context=context)
        self.assertEqual(result["gaussian_backend"], "dense_fallback")
        self.assertAlmostEqual(result["logp_star"], expected, delta=1e-10)

    def test_large_cancellation_selects_dense_fallback(self):
        # Amplifying the signal creates a large background-to-signal evidence cancellation.
        y = self.y * 10000.
        null, context, expected = self.dense_reference(y, self.hp, .885860422485822, 1)
        result = model.compute_alt_loge_point(y, self.hp, 1.869, 1., null, .885860422485822, alt_context=context)
        self.assertEqual(result["gaussian_backend"], "dense_fallback")
        self.assertAlmostEqual(result["logp_star"], expected, delta=1e-8)

    def test_guard_rejects_nonfinite_or_cancelling_density_ratio(self):
        self.assertIsNone(model._gaussian_eta_log_density(
            -1e20, np.array([0.]), np.array([1.]), np.array([1e10]),
            (np.array([[1.]]), False), np.array([1e10])))
        self.assertIsNone(model._gaussian_eta_log_density(
            float("nan"), np.array([0.]), np.array([1.]), np.array([0.]),
            (np.array([[1.]]), False), np.array([0.])))

    def test_independent_dense_density_with_collinear_and_zero_profiles(self):
        rng = np.random.default_rng(213)
        y = rng.normal(size=20)
        design = rng.normal(size=(20, 3))
        design[:, 2] = design[:, 0]
        a = np.array([.1, -.2, .3])
        b = np.array([.05, .5, 2.])
        background = model.log_mvn_density(y, np.zeros(len(y)), np.eye(len(y)))
        for W in (design, np.zeros_like(design)):
            with self.subTest(zero=not W.any()):
                _, _, mean, factor, rhs = model._eta_posterior_system(W, y, a, b)
                actual = model._gaussian_eta_log_density(background, a, b, mean, factor, rhs)
                expected = model.log_mvn_density(y, W @ a, np.eye(len(y)) + (W * b**2) @ W.T)
                self.assertIsNotNone(actual)
                self.assertAlmostEqual(actual, expected, delta=1e-11)


if __name__ == "__main__":
    unittest.main()
