import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

import meldz
from meldz.model_comparison import (
    DEFAULT_COMPONENT_PRIORS,
    DEFAULT_NUISANCE_LOCATION_STEP_UM,
    build_observed_location_grid,
    component_posterior,
    fit_composite_linedet,
    fit_one_nuisance_feature,
    make_nuisance_hyperparams,
)
from meldz.model import get_active
from meldz.presets import build_jwst_setup
from validation.r_parity.scripts.fit_jwst_spectrum import write_summary


class ObservedSupportGridTest(unittest.TestCase):
    def test_defaults_drive_the_documented_candidate_comparison(self):
        self.assertEqual(DEFAULT_NUISANCE_LOCATION_STEP_UM, 0.000375)
        self.assertEqual(
            dict(DEFAULT_COMPONENT_PRIORS),
            {"M00": 0.8, "M01": 0.1, "M1": 0.1},
        )

    def test_grid_excludes_gaps_and_normalizes_support_mass(self):
        wavelength = np.array([1.000, 1.004, 1.012, 1.016, 1.100, 1.104])

        grid = build_observed_location_grid(wavelength, step_um=0.0015)

        self.assertFalse(np.any((grid.mu > 1.004) & (grid.mu < 1.012)))
        self.assertFalse(np.any((grid.mu > 1.016) & (grid.mu < 1.100)))
        self.assertAlmostEqual(float(grid.prior_weight.sum()), 1.0, places=12)
        self.assertTrue(np.all(grid.prior_weight > 0.0))

    def test_singleton_support_segment_receives_positive_mass(self):
        grid = build_observed_location_grid(
            np.array([1.000, 1.008, 1.012, 1.016]), step_um=0.0015
        )

        singleton = grid.loc[grid.segment == 0]
        self.assertEqual(singleton.mu.tolist(), [1.000])
        self.assertGreater(float(singleton.iloc[0].prior_weight), 0.0)


class ComponentPosteriorTest(unittest.TestCase):
    def test_extreme_log_evidences_normalize_stably(self):
        result = component_posterior(
            {"M00": -2000.0, "M01": -1000.0, "M1": 0.0},
            DEFAULT_COMPONENT_PRIORS,
        )

        self.assertAlmostEqual(sum(result.values()), 1.0)
        self.assertEqual(result["M1"], 1.0)


def toy_spectrum():
    frames = []
    for name, lower, upper in (
        ("F115W", 1.013, 1.283),
        ("F150W", 1.330, 1.671),
        ("F200W", 1.751, 2.240),
    ):
        wavelength = np.linspace(lower + 0.001, upper - 0.001, 12)
        frames.append(
            pd.DataFrame(
                {
                    "filter": name,
                    "wavelength": wavelength,
                    "flux": np.zeros(12),
                    "err": np.ones(12),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class OneFeatureEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.data = toy_spectrum()
        self.setup = build_jwst_setup(
            self.data,
            zeta_grid=np.array([0.5]),
            delta_grid=np.array([1.0, 1.5]),
        )
        self.y = self.data["flux"].to_numpy(float)
        self.original_missing_intervals = (
            self.setup.hyperparams.missing_intervals.copy()
        )

    def test_nuisance_hyperparams_include_observed_gap_endpoint(self):
        lower, endpoint = self.setup.hyperparams.missing_intervals[0]
        endpoint_hp = make_nuisance_hyperparams(
            self.setup.hyperparams,
            location=float(endpoint),
            amplitude_location=0.10,
            amplitude_scale=0.05,
        )
        gap_hp = make_nuisance_hyperparams(
            self.setup.hyperparams,
            location=float((lower + endpoint) / 2.0),
            amplitude_location=0.10,
            amplitude_scale=0.05,
        )

        endpoint_active = get_active(
            endpoint_hp.lambdas, np.array([0.0]), endpoint_hp
        )["active"]
        gap_active = get_active(
            gap_hp.lambdas, np.array([0.0]), gap_hp
        )["active"]
        self.assertEqual(int(endpoint_active.sum()), 1)
        self.assertEqual(int(gap_active.sum()), 0)
        np.testing.assert_array_equal(
            self.setup.hyperparams.missing_intervals,
            self.original_missing_intervals,
        )

    def test_evidence_uses_support_weights_and_fixed_sigma2(self):
        calls = []

        def fake_point(y, hp, zeta, delta, null_model, sigma2, **kwargs):
            calls.append((float(hp.lab[0]), float(zeta), float(delta), sigma2))
            return {"loge": float(hp.lab[0] + delta), "K": 1}

        wavelength = np.array([1.0, 1.1, 2.0, 2.1])
        hyperparams = self.setup.hyperparams
        hyperparams = hyperparams.__class__(
            **{
                **hyperparams.__dict__,
                "lambdas": wavelength,
                "err": np.ones(4),
                "background_region_labels": None,
                "background_bases_by_region": (),
                "n_bases": 4,
            }
        )
        delta_grid = np.array([1.0, 2.0])
        delta_weights = np.array([0.8, 0.2])
        with patch(
            "meldz.model.compute_null_model",
            return_value={"log_evidence_null": -3.0},
        ), patch(
            "meldz.model.make_alt_context", return_value={"frozen": True}
        ), patch(
            "meldz.model.compute_alt_loge_point", side_effect=fake_point
        ):
            fitted = fit_one_nuisance_feature(
                np.zeros(4),
                hyperparams,
                delta_grid=delta_grid,
                delta_prior_weights=delta_weights,
                sigma2=0.75,
                location_step_um=0.2,
                n_jobs=1,
            )

        grid = build_observed_location_grid(wavelength, step_um=0.2)
        expected_terms = [
            float(
                row.mu
                + delta
                + np.log(row.prior_weight)
                + np.log(delta_weight)
            )
            for row in grid.itertuples(index=False)
            for delta, delta_weight in zip(delta_grid, delta_weights)
        ]
        self.assertAlmostEqual(fitted["log_m01"], float(logsumexp(expected_terms)))
        self.assertEqual(len(calls), len(grid) * len(delta_grid))
        self.assertTrue(all(call[1] == 0.0 for call in calls))
        self.assertTrue(all(call[3] == 0.75 for call in calls))

    def test_serial_and_parallel_nuisance_evidence_agree(self):
        keywords = {
            "delta_grid": np.array([1.0, 1.5]),
            "sigma2": 0.5,
            "location_step_um": 0.2,
            "blas_threads": 1,
        }

        serial = fit_one_nuisance_feature(
            self.y, self.setup.hyperparams, n_jobs=1, **keywords
        )
        parallel = fit_one_nuisance_feature(
            self.y, self.setup.hyperparams, n_jobs=2, **keywords
        )

        self.assertAlmostEqual(serial["log_m01"], parallel["log_m01"], places=10)
        self.assertAlmostEqual(
            float(serial["mu_posterior"].post_weight.sum()), 1.0, places=10
        )
        self.assertAlmostEqual(
            float(serial["delta_posterior"].post_weight.sum()), 1.0, places=10
        )


class CompositeFitTest(unittest.TestCase):
    def setUp(self):
        self.data = toy_spectrum()
        self.setup = build_jwst_setup(
            self.data,
            zeta_grid=np.array([0.5]),
            delta_grid=np.array([1.0, 1.5]),
        )
        self.y = self.data["flux"].to_numpy(float)

    def test_fit_combines_components_and_preserves_conditional_redshift(self):
        zeta_posterior = pd.DataFrame(
            {"zeta": [0.5], "post_weight": [1.0]}
        )
        structured = {
            "log_BF": 3.0,
            "log_evidence_alt": -7.0,
            "log_evidence_null": -10.0,
            "sigma2_alt": 0.5,
            "zeta_posterior": zeta_posterior,
        }
        nuisance = {
            "log_m00": -10.0,
            "log_m01": -8.0,
            "mu_hat": 1.5,
            "delta_hat": 1.0,
            "parameter_grid": pd.DataFrame({"mu": [1.5]}),
            "mu_posterior": pd.DataFrame({"mu": [1.5], "post_weight": [1.0]}),
            "delta_posterior": pd.DataFrame(
                {"delta": [1.0], "post_weight": [1.0]}
            ),
            "n_parameter_rows": 1,
            "n_successful_rows": 1,
            "runtime_seconds": 0.1,
        }
        with patch(
            "meldz.model_comparison.fit_linedet_grid", return_value=structured
        ) as structured_fit, patch(
            "meldz.model_comparison.fit_one_nuisance_feature",
            return_value=nuisance,
        ) as nuisance_fit:
            result = fit_composite_linedet(
                self.y,
                self.setup.hyperparams,
                self.setup.zeta_grid,
                self.setup.delta_grid,
                delta_prior_weights=np.array([0.8, 0.2]),
            )

        self.assertEqual(result["log_evidence_m00"], -10.0)
        self.assertEqual(result["log_evidence_m01"], -8.0)
        self.assertEqual(result["log_evidence_m1"], -7.0)
        self.assertAlmostEqual(
            result["posterior_probability_m00"]
            + result["posterior_probability_m01"]
            + result["posterior_probability_m1"],
            1.0,
        )
        self.assertIs(result["zeta_posterior"], zeta_posterior)
        structured_fit.assert_called_once()
        nuisance_fit.assert_called_once()
        np.testing.assert_allclose(
            structured_fit.call_args.kwargs["delta_prior_weights"],
            [0.8, 0.2],
        )
        np.testing.assert_allclose(
            nuisance_fit.call_args.kwargs["delta_prior_weights"],
            [0.8, 0.2],
        )

    def test_fit_requires_shared_m1_variance(self):
        with self.assertRaisesRegex(ValueError, "shared_m1"):
            fit_composite_linedet(
                self.y,
                self.setup.hyperparams,
                self.setup.zeta_grid,
                self.setup.delta_grid,
                sigma2_convention="model_specific",
            )
        with self.assertRaisesRegex(ValueError, "shared_m1"):
            fit_composite_linedet(
                self.y,
                self.setup.hyperparams,
                self.setup.zeta_grid,
                self.setup.delta_grid,
                sigma2=0.5,
                sigma2_null=0.7,
            )

    def test_top_level_fit_uses_four_models(self):
        self.assertIs(meldz.fit, meldz.fit_four_models)

    def test_example_summary_reports_composite_decision_fields(self):
        result = {
            "log_BF": 3.0,
            "log_BF_1_composite0": 1.0,
            "posterior_probability_m00": 0.1,
            "posterior_probability_m01": 0.2,
            "posterior_probability_m0": 0.3,
            "posterior_probability_m1": 0.7,
            "structured_detected": True,
            "high_confidence_structured": False,
            "zeta_hat": 0.5,
            "delta_hat": 1.0,
            "sigma2": 0.5,
            "sigma2_alt": 0.5,
            "sigma2_null": 0.5,
            "sigma2_convention": "shared_m1",
            "sigma2_source": "provided",
            "hpd_set": pd.DataFrame({"lower": [0.4], "upper": [0.6]}),
            "zeta_posterior": pd.DataFrame(
                {"zeta": [0.5], "post_weight": [1.0]}
            ),
        }
        required = {
            "log_BF_smooth_only",
            "log_BF_1_composite0",
            "posterior_probability_m00",
            "posterior_probability_m01",
            "posterior_probability_m1",
            "structured_detected",
            "high_confidence_structured",
        }

        with TemporaryDirectory() as temporary:
            write_summary(result, Path(temporary))
            columns = set(pd.read_csv(Path(temporary) / "fit_summary.csv").columns)

        self.assertTrue(required.issubset(columns))


if __name__ == "__main__":
    unittest.main()
