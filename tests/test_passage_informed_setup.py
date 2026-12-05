from fixture_helpers import build_legacy_jwst_setup

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import meldz
from meldz.model import get_constraints
from meldz.presets import PASSAGE_PRIOR_CONFIGURATIONS


ROOT = Path(__file__).resolve().parents[1]


class PassageInformedSetupTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.2],
                "flux": [0.0, 1.0, 0.0],
                "err": [0.2, 0.2, 0.2],
            }
        )
        self.observed_intervals = [(1.0, 1.2)]

    def test_default_setup_is_frozen_revision_specification(self):
        setup = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
        )
        hp = setup.hyperparams

        expected = [
            ("OII", 0.3727092),
            ("OII", 0.3729875),
            ("Hgamma", 0.4341684),
            ("Hbeta", 0.4862683),
            ("OIII", 0.4960295),
            ("OIII", 0.5008240),
            ("Halpha", 0.6564610),
            ("NII", 0.6549850),
            ("NII", 0.6585280),
            ("SII", 0.6718290),
            ("SII", 0.6732670),
            ("[SIII]", 0.9071100),
            ("[SIII]", 0.9533200),
            ("PaBeta", 1.2821600),
            ("PaAlpha", 1.8756100),
        ]
        self.assertEqual(hp.lines, [name for name, _ in expected])
        np.testing.assert_allclose(hp.lab, [wave for _, wave in expected])
        np.testing.assert_array_equal(
            hp.eta_parent_ind,
            [0, 0, 0, 0, 0, 5, 0, 7, 7, 0, 0, 0, 12, 0, 0],
        )
        np.testing.assert_allclose(
            hp.eta_fac,
            [0, 0, 0, 0, 0, 3, 0, 1 / 30, 1 / 10, 0, 0, 0, 2.48, 0, 0],
        )
        self.assertEqual(setup.zeta_grid[0], 0.001)
        self.assertEqual(setup.zeta_grid[-1], 3.999)
        self.assertEqual(len(setup.zeta_grid), 3999)
        self.assertEqual(hp.zmin, 0.0)
        self.assertEqual(hp.zmax, 4.0)
        self.assertEqual((hp.a4, hp.b4), (3.0, 3.0))
        expected_nodes, expected_weights = meldz.uniform_midpoint_rule(
            lower=1.0,
            upper=3.0,
            cells=5,
        )
        np.testing.assert_allclose(setup.delta_grid, expected_nodes)
        np.testing.assert_allclose(setup.delta_prior_weights, expected_weights)

        idx = {
            (name, round(wave, 7)): i
            for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))
        }
        halpha = idx[("Halpha", round(0.6564610, 7))]
        hbeta = idx[("Hbeta", round(0.4862683, 7))]
        self.assertAlmostEqual(hp.a2_vec[halpha], 0.10 * 15 / 17)
        self.assertAlmostEqual(hp.b2_vec[halpha], 0.05 * 15 / 17)
        self.assertAlmostEqual(hp.a2_vec[hbeta], 0.05)
        self.assertAlmostEqual(hp.b2_vec[hbeta], 0.025)

    def test_legacy_setup_reproduces_pre_revision_specification(self):
        setup = build_legacy_jwst_setup(self.data)
        hp = setup.hyperparams
        np.testing.assert_allclose(setup.delta_grid, [1.0, 1.5, 2.0, 2.5, 3.0])
        np.testing.assert_allclose(setup.delta_prior_weights, np.full(5, 0.2))
        np.testing.assert_allclose(hp.eta_fac[[1, 5, 9, 11]], [1.0, 2.98, 1.355, 2.5])
        np.testing.assert_allclose(hp.a2_vec[[4, 5, 6]], [0.2, 0.596, 0.2])

    def test_passage_setup_has_transparent_component_hyperparameters(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
        ).hyperparams
        idx = {(name, round(wave, 7)): i for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))}

        o3_blue = idx[("OIII", round(0.4960295, 7))]
        o3_red = idx[("OIII", round(0.5008240, 7))]
        halpha = idx[("Halpha", round(0.6564610, 7))]
        self.assertAlmostEqual(hp.a2_vec[o3_red], 0.075)
        self.assertAlmostEqual(hp.b2_vec[o3_red], 0.0375)
        self.assertAlmostEqual(hp.a2_vec[o3_blue], 0.025)
        self.assertAlmostEqual(hp.b2_vec[o3_blue], 0.0125)

        nii_blue = idx[("NII", round(0.6549850, 7))]
        nii_red = idx[("NII", round(0.6585280, 7))]
        np.testing.assert_allclose(
            hp.a2_vec[[halpha, nii_blue, nii_red]],
            0.1 * np.array([15 / 17, 1 / 34, 3 / 34]),
        )
        np.testing.assert_allclose(
            hp.b2_vec[[halpha, nii_blue, nii_red]],
            0.05 * np.array([15 / 17, 1 / 34, 3 / 34]),
        )

        for name in ("Hbeta", "PaBeta", "PaAlpha"):
            line_index = hp.lines.index(name)
            self.assertAlmostEqual(hp.a2_vec[line_index], 0.05)
            self.assertAlmostEqual(hp.b2_vec[line_index], 0.025)

    def test_passage_setup_calibrates_priors_by_total_feature(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="candidate_default",
            weak_location=0.08,
            weak_scale=0.04,
            strong_location=0.2,
            strong_scale=0.1,
        ).hyperparams
        idx = {
            (name, round(wave, 7)): i
            for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))
        }

        o2_blue = idx[("OII", round(0.3727092, 7))]
        o2_red = idx[("OII", round(0.3729875, 7))]
        o3_blue = idx[("OIII", round(0.4960295, 7))]
        o3_red = idx[("OIII", round(0.5008240, 7))]
        halpha = idx[("Halpha", round(0.6564610, 7))]
        nii_blue = idx[("NII", round(0.6549850, 7))]
        nii_red = idx[("NII", round(0.6585280, 7))]
        s2_blue = idx[("SII", round(0.6718290, 7))]
        s2_red = idx[("SII", round(0.6732670, 7))]
        s3_blue = idx[("[SIII]", round(0.9071100, 7))]
        s3_red = idx[("[SIII]", round(0.9533200, 7))]

        np.testing.assert_allclose(hp.a2_vec[[o3_blue, o3_red]], [0.05, 0.15])
        np.testing.assert_allclose(hp.b2_vec[[o3_blue, o3_red]], [0.025, 0.075])
        np.testing.assert_allclose(
            hp.a2_vec[[halpha, nii_blue, nii_red]],
            0.2 * np.array([15 / 17, 1 / 34, 3 / 34]),
        )
        np.testing.assert_allclose(
            hp.b2_vec[[halpha, nii_blue, nii_red]],
            0.1 * np.array([15 / 17, 1 / 34, 3 / 34]),
        )

        np.testing.assert_allclose(hp.a2_vec[[o2_blue, o2_red]], [0.032, 0.048])
        np.testing.assert_allclose(
            hp.b2_vec[[o2_blue, o2_red]],
            0.04 * np.array([1., 1.5]) / np.linalg.norm([1., 1.5]),
        )

        s2_ratio = 1.0 / 1.4
        s2_weights = np.array([1.0, s2_ratio]) / (1.0 + s2_ratio)
        s2_scales = 0.04 * s2_weights / np.linalg.norm(s2_weights)
        np.testing.assert_allclose(
            hp.a2_vec[[s2_blue, s2_red]], 0.08 * s2_weights
        )
        np.testing.assert_allclose(hp.b2_vec[[s2_blue, s2_red]], s2_scales)

        np.testing.assert_allclose(
            hp.a2_vec[[s3_blue, s3_red]],
            [0.08 / 3.48, 2.48 * 0.08 / 3.48],
        )
        np.testing.assert_allclose(
            hp.b2_vec[[s3_blue, s3_red]],
            [0.04 / 3.48, 2.48 * 0.04 / 3.48],
        )

        self.assertAlmostEqual(np.sum(hp.a2_vec[[o2_blue, o2_red]]), 0.08)
        self.assertAlmostEqual(np.linalg.norm(hp.b2_vec[[o2_blue, o2_red]]), 0.04)
        self.assertAlmostEqual(np.sum(hp.a2_vec[[s2_blue, s2_red]]), 0.08)
        self.assertAlmostEqual(np.linalg.norm(hp.b2_vec[[s2_blue, s2_red]]), 0.04)
        self.assertAlmostEqual(np.sum(hp.a2_vec[[o3_blue, o3_red]]), 0.2)
        self.assertAlmostEqual(np.sum(hp.b2_vec[[o3_blue, o3_red]]), 0.1)
        self.assertAlmostEqual(
            np.sum(hp.a2_vec[[halpha, nii_blue, nii_red]]), 0.2
        )
        self.assertAlmostEqual(
            np.sum(hp.b2_vec[[halpha, nii_blue, nii_red]]), 0.1
        )
        self.assertAlmostEqual(np.sum(hp.a2_vec[[s3_blue, s3_red]]), 0.08)
        self.assertAlmostEqual(np.sum(hp.b2_vec[[s3_blue, s3_red]]), 0.04)

    def test_passage_setup_enforces_documented_oii_and_sii_ratio_directions(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="candidate_default",
        ).hyperparams
        np.testing.assert_allclose(hp.eta_fac[[0, 1, 9, 10]], 0.0)

        oii_D, _ = get_constraints(np.array([1, 2]), hp)
        for eta in ([1.0, 0.38], [1.0, 1.50]):
            self.assertTrue(np.all(oii_D @ eta >= -1.0e-12))
        for eta in ([1.0, 0.379], [1.0, 1.501]):
            self.assertTrue(np.any(oii_D @ eta < -1.0e-12))

        sii_D, _ = get_constraints(np.array([10, 11]), hp)
        for eta in ([0.42, 1.0], [1.47, 1.0]):
            self.assertTrue(np.all(sii_D @ eta >= -1.0e-12))
        for eta in ([0.419, 1.0], [1.471, 1.0]):
            self.assertTrue(np.any(sii_D @ eta < -1.0e-12))

    def test_passage_setup_uses_passage_fixed_ratios(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
        ).hyperparams
        idx = {
            (name, round(wave, 7)): i
            for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))
        }
        self.assertAlmostEqual(
            hp.eta_fac[idx[("OIII", round(0.5008240, 7))]], 3.0
        )
        self.assertAlmostEqual(
            hp.eta_fac[idx[("[SIII]", round(0.9533200, 7))]], 2.48
        )

    def test_passage_setup_accepts_scale_consistent_strong_prior(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="passage_core",
            strong_scale=0.1,
        ).hyperparams
        idx = {(name, round(wave, 7)): i for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))}

        o3_blue = idx[("OIII", round(0.4960295, 7))]
        o3_red = idx[("OIII", round(0.5008240, 7))]
        halpha = idx[("Halpha", round(0.6564610, 7))]
        self.assertAlmostEqual(hp.b2_vec[halpha], 0.1)
        self.assertAlmostEqual(hp.b2_vec[o3_red], 0.075)
        self.assertAlmostEqual(hp.b2_vec[o3_blue], 0.025)
        self.assertAlmostEqual(hp.a2_vec[halpha], 0.1)

    def test_passage_setup_accepts_scale_consistent_diffuse_prior(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="passage_core",
            weak_scale=0.1,
            strong_scale=1.0,
        ).hyperparams
        idx = {(name, round(wave, 7)): i for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))}

        oii_blue = idx[("OII", round(0.3727092, 7))]
        halpha = idx[("Halpha", round(0.6564610, 7))]
        self.assertAlmostEqual(hp.b2_vec[oii_blue], 0.1 / np.linalg.norm([1., 1.5]))
        self.assertAlmostEqual(hp.b2_vec[halpha], 1.0)

    def test_passage_setup_accepts_custom_weak_location_and_scale(self):
        hp = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="passage_core",
            weak_location=0.04,
            weak_scale=0.02,
            strong_scale=0.1,
        ).hyperparams
        idx = {(name, round(wave, 7)): i for i, (name, wave) in enumerate(zip(hp.lines, hp.lab))}

        oii_blue = idx[("OII", round(0.3727092, 7))]
        halpha = idx[("Halpha", round(0.6564610, 7))]
        self.assertAlmostEqual(hp.a2_vec[oii_blue], 0.016)
        self.assertAlmostEqual(hp.b2_vec[oii_blue], 0.02 / np.linalg.norm([1., 1.5]))
        self.assertAlmostEqual(hp.a2_vec[halpha], 0.1)
        self.assertAlmostEqual(hp.b2_vec[halpha], 0.1)

    def test_named_prior_configurations_match_the_frozen_pair(self):
        self.assertEqual(
            PASSAGE_PRIOR_CONFIGURATIONS,
            {
                "passage_calibrated_primary": {
                    "weak_location": 0.05,
                    "weak_scale": 0.025,
                    "strong_location": 0.10,
                    "strong_scale": 0.05,
                },
                "higher_scale_sensitivity": {
                    "weak_location": 0.08,
                    "weak_scale": 0.04,
                    "strong_location": 0.20,
                    "strong_scale": 0.10,
                },
            },
        )
        for values in PASSAGE_PRIOR_CONFIGURATIONS.values():
            hp = meldz.build_jwst_setup(
                self.data,
                observed_intervals=self.observed_intervals,
                **values,
            ).hyperparams
            self.assertEqual(len(hp.lab), 15)

    def test_passage_setup_supports_named_line_inventories(self):
        core = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="passage_core",
        ).hyperparams
        candidate = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="candidate_default",
        ).hyperparams
        expanded = meldz.build_jwst_setup(
            self.data,
            observed_intervals=self.observed_intervals,
            line_inventory="expanded_weak",
        ).hyperparams

        self.assertEqual(
            set(core.lines),
            {"OII", "Hbeta", "OIII", "Halpha", "[SIII]", "PaBeta", "PaAlpha"},
        )
        self.assertIn("PaAlpha", candidate.lines)
        self.assertNotIn("NeIII", candidate.lines)
        self.assertEqual(
            set(expanded.lines).difference(candidate.lines),
            {"NeIII", "Hdelta", "PaGamma"},
        )

        for name in ("NeIII", "Hdelta", "PaGamma"):
            index = expanded.lines.index(name)
            self.assertAlmostEqual(expanded.a2_vec[index], 0.05)
            self.assertAlmostEqual(expanded.b2_vec[index], 0.025)
            self.assertEqual(expanded.eta_fac[index], 0.0)

    def test_feature_level_setup_has_finite_one_point_marginal_likelihood(self):
        data = meldz.read_jwst_dat(
            ROOT
            / "tests"
            / "fixtures"
            / "raw_jwst_dat"
            / "Par028_00004.specG115pG150pG200_1D.dat"
        )
        setup = meldz.build_jwst_setup(
            data,
            observed_intervals=[(1.03, 1.28), (1.33, 1.67), (1.78, 2.25)],
            line_inventory="passage_core",
            weak_location=0.08,
            weak_scale=0.04,
            strong_location=0.2,
            strong_scale=0.1,
            zeta_grid=np.array([1.75]),
            delta_grid=np.array([2.0]),
        )
        result = meldz.fit(
            data["flux"].to_numpy(float),
            setup.hyperparams,
            setup.zeta_grid,
            setup.delta_grid,
            zeta_resolution=setup.zeta_resolution,
            n_jobs=1,
        )
        self.assertTrue(np.isfinite(result["log_evidence_alt"]))
        self.assertTrue(np.isfinite(result["log_BF"]))


if __name__ == "__main__":
    unittest.main()
