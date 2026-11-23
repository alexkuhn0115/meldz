import unittest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import meldz
from meldz.model import get_active, load_hyperparams_from_fixture, make_background_basis


class JWSTSetupTests(unittest.TestCase):
    def test_revision_setup_uses_boundary_enriched_regional_background(self):
        data = pd.DataFrame(
            {
                "filter": np.repeat(["F115W", "F150W", "F200W"], 10),
                "wavelength": np.concatenate(
                    [
                        np.linspace(1.014, 1.28, 10),
                        np.linspace(1.33, 1.67, 10),
                        np.linspace(1.751, 2.24, 10),
                    ]
                ),
                "flux": np.zeros(30),
                "err": np.full(30, 0.2),
            }
        )

        setup = meldz.build_jwst_setup(data)
        hp = setup.hyperparams

        self.assertEqual(hp.background_bases_by_region, (6, 7, 9))
        np.testing.assert_array_equal(
            hp.background_region_labels,
            np.repeat([0, 1, 2], 10),
        )
        self.assertEqual(hp.n_bases, 22)
        basis = make_background_basis(
            hp.lambdas,
            hp.n_bases,
            hp.degree,
            region_labels=hp.background_region_labels,
            bases_by_region=hp.background_bases_by_region,
            knots_by_region=hp.background_knots_by_region,
        )
        self.assertEqual(basis.shape, (30, 21))
        self.assertEqual(
            np.linalg.matrix_rank(np.column_stack([np.ones(30), basis])),
            22,
        )

    def test_jwst_setup_uses_actual_outer_support_without_splitting_internal_gaps(self):
        data = pd.DataFrame(
            {
                "filter": ["F115W"] * 7,
                "wavelength": [1.014, 1.02, 1.03, 1.05, 1.08, 1.09, 1.10],
                "flux": [0.0] * 7,
                "err": [0.2] * 7,
            }
        )

        with self.assertWarnsRegex(RuntimeWarning, "F115W.*2 expected cells"):
            setup = meldz.build_jwst_setup(data)

        self.assertEqual(setup.hyperparams.lower, 1.014)
        self.assertEqual(setup.hyperparams.upper, 1.10)
        self.assertEqual(setup.hyperparams.missing_intervals.shape, (0, 2))

        halpha = setup.hyperparams.lines.index("Halpha")
        halpha_lab = setup.hyperparams.lab[halpha]
        redshifts = np.array(
            [
                1.03 / halpha_lab - 1.0,
                1.065 / halpha_lab - 1.0,
                1.20 / halpha_lab - 1.0,
            ]
        )
        active = get_active(
            setup.hyperparams.lambdas,
            redshifts,
            setup.hyperparams,
        )["active_star"][:, halpha]

        np.testing.assert_array_equal(active, [1, 1, 0])

    def test_jwst_setup_derives_missing_coverage_from_observed_intervals(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.8, 1.9],
                "flux": [0.0, 1.0, 0.5, 0.0],
                "err": [0.2, 0.3, 0.2, 0.3],
            }
        )

        setup = meldz.build_jwst_setup(
            data,
            observed_intervals=[(0.95, 1.2), (1.7, 2.0)],
        )

        self.assertEqual(setup.hyperparams.lower, 0.95)
        self.assertEqual(setup.hyperparams.upper, 2.0)
        np.testing.assert_allclose(
            setup.hyperparams.missing_intervals,
            [[1.2, 1.7]],
        )

    def test_revision_jwst_setup_uses_scaled_beta_redshift_prior(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1],
                "flux": [0.0, 1.0],
                "err": [0.2, 0.3],
            }
        )

        revision = meldz.build_jwst_setup(
            data,
            observed_intervals=[(1.0, 1.1)],
        )
        legacy = meldz.build_legacy_jwst_setup(data)

        self.assertEqual(revision.hyperparams.a4, 3.0)
        self.assertEqual(revision.hyperparams.b4, 3.0)
        self.assertEqual(legacy.hyperparams.a4, 3.0)
        self.assertEqual(legacy.hyperparams.b4, 3.0)

    def test_jwst_setup_rejects_coverage_inconsistent_with_data(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.8, 1.9],
                "flux": [0.0, 1.0, 0.5, 0.0],
                "err": [0.2, 0.3, 0.2, 0.3],
            }
        )

        with self.assertRaisesRegex(ValueError, "outside observed_intervals"):
            meldz.build_jwst_setup(
                data,
                observed_intervals=[(0.95, 1.2)],
            )

    def test_jwst_setup_rejects_an_interval_without_observations(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1],
                "flux": [0.0, 1.0],
                "err": [0.2, 0.3],
            }
        )

        with self.assertRaisesRegex(ValueError, "contains no spectrum wavelengths"):
            meldz.build_jwst_setup(
                data,
                observed_intervals=[(0.95, 1.2), (1.7, 2.0)],
            )

    def test_fit_jwst_spectrum_example_has_help(self):
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "examples" / "fit_jwst_spectrum.py"),
                "--help",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("prepared JWST spectrum", completed.stdout)
        self.assertIn("--prepared-csv", completed.stdout)
        self.assertIn("--object-id", completed.stdout)
        self.assertIn("--observed-interval", completed.stdout)

    def test_fit_jwst_spectrum_example_writes_posterior_odds_outputs(self):
        script = (ROOT / "examples" / "fit_jwst_spectrum.py").read_text()

        self.assertIn("delta_prior_weights=setup.delta_prior_weights", script)
        self.assertIn("posterior_odds_sensitivity.csv", script)
        self.assertIn("posterior_odds_sensitivity.png", script)
        self.assertIn("plot_posterior_odds_sensitivity", script)

    def test_single_spectrum_notebook_includes_posterior_odds_plot(self):
        notebook = json.loads(
            (ROOT / "examples" / "jwst_single_spectrum_walkthrough.ipynb").read_text()
        )
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )

        self.assertIn("posterior_odds_sensitivity", source)
        self.assertIn("plot_posterior_odds_sensitivity", source)
        self.assertIn("active_line_intensities", source)
        self.assertIn("delta_prior_weights=setup.delta_prior_weights", source)
        self.assertNotIn("from meldz.model import get_active", source)

    def test_public_jwst_setup_matches_r_parity_hyperparams(self):
        raw = meldz.prepare_jwst_dat_batch(
            ROOT / "examples" / "raw_jwst_dat",
            redshifts=ROOT / "examples" / "raw_jwst_dat" / "redshifts.dat",
        )

        for object_id, spec_name in [
            ("00004", "spec_00004"),
            ("00033", "spec_00033"),
            ("02263", "spec_02263"),
        ]:
            with self.subTest(object_id=object_id):
                data = raw.loc[raw["object_id"] == object_id].reset_index(drop=True)
                setup = meldz.build_legacy_jwst_setup(data)
                expected, expected_basis = load_hyperparams_from_fixture(
                    ROOT / "validation" / "r_parity" / "fixtures" / spec_name
                )

                got = setup.hyperparams
                np.testing.assert_allclose(got.lambdas, expected.lambdas)
                np.testing.assert_allclose(got.err, expected.err)
                np.testing.assert_allclose(got.lab, expected.lab)
                self.assertEqual(got.lines, expected.lines)
                np.testing.assert_allclose(got.eta_fac, expected.eta_fac)
                np.testing.assert_array_equal(
                    got.eta_parent_ind, expected.eta_parent_ind
                )
                np.testing.assert_array_equal(
                    got.eta_parent_ind,
                    [0, 1, 0, 0, 0, 5, 0, 0, 0, 9, 0, 11, 0],
                )
                np.testing.assert_array_equal(got.lab_free_ind, expected.lab_free_ind)
                np.testing.assert_array_equal(got.lab_fix_ind, expected.lab_fix_ind)
                self.assertEqual(got.n_bases, expected.n_bases)
                self.assertEqual(got.degree, expected.degree)
                self.assertEqual(got.zmin, expected.zmin)
                self.assertEqual(got.zmax, expected.zmax)
                self.assertAlmostEqual(got.lower, expected.lower)
                self.assertAlmostEqual(got.upper, expected.upper)
                np.testing.assert_allclose(got.missing_intervals, expected.missing_intervals)
                self.assertEqual(got.a0, expected.a0)
                self.assertEqual(got.b0, expected.b0)
                self.assertEqual(got.a1, expected.a1)
                self.assertEqual(got.b1, expected.b1)
                self.assertEqual(got.a4, expected.a4)
                self.assertEqual(got.b4, expected.b4)
                np.testing.assert_allclose(got.a2_vec, expected.a2_vec)
                np.testing.assert_allclose(got.b2_vec, expected.b2_vec)

                basis = make_background_basis(got.lambdas, got.n_bases, got.degree)
                np.testing.assert_allclose(basis, expected_basis, rtol=1e-10, atol=1e-10)

                np.testing.assert_allclose(
                    setup.delta_grid,
                    [1.0, 1.5, 2.0, 2.5, 3.0],
                )
                np.testing.assert_allclose(
                    setup.delta_prior_weights,
                    np.full(5, 0.2),
                )
                self.assertEqual(setup.zeta_resolution, 0.001)
                self.assertEqual(setup.zeta_grid[0], 0.001)
                self.assertEqual(setup.zeta_grid[-1], 3.999)
                self.assertEqual(len(setup.zeta_grid), 3999)

    def test_jwst_setup_accepts_error_or_err_column(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1],
                "flux": [0.0, 1.0],
                "error": [0.2, 0.3],
            }
        )

        setup = meldz.build_jwst_setup(
            data,
            observed_intervals=[(1.0, 1.1)],
        )

        self.assertAlmostEqual(float(setup.delta_prior_weights.sum()), 1.0)

    def test_custom_line_width_grid_defaults_to_equal_weights(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1],
                "flux": [0.0, 1.0],
                "err": [0.2, 0.3],
            }
        )

        setup = meldz.build_jwst_setup(
            data,
            observed_intervals=[(1.0, 1.1)],
            delta_grid=[1.0, 2.0, 3.0],
        )

        np.testing.assert_allclose(setup.delta_grid, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(setup.delta_prior_weights, [1 / 3, 1 / 3, 1 / 3])

        np.testing.assert_allclose(setup.hyperparams.err, [0.2, 0.3])

    def test_jwst_setup_rejects_invalid_flux_or_error_values(self):
        base = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1],
                "flux": [0.0, 1.0],
                "err": [0.2, 0.3],
            }
        )

        bad_flux = base.copy()
        bad_flux.loc[0, "flux"] = np.nan
        with self.assertRaisesRegex(ValueError, "flux values must be finite"):
            meldz.build_jwst_setup(
                bad_flux,
                observed_intervals=[(1.0, 1.1)],
            )

        bad_error = base.copy()
        bad_error.loc[0, "err"] = np.nan
        with self.assertRaisesRegex(ValueError, "error values must be finite"):
            meldz.build_jwst_setup(
                bad_error,
                observed_intervals=[(1.0, 1.1)],
            )

        zero_error = base.copy()
        zero_error.loc[0, "err"] = 0.0
        with self.assertRaisesRegex(ValueError, "error values must be positive"):
            meldz.build_jwst_setup(
                zero_error,
                observed_intervals=[(1.0, 1.1)],
            )

    def test_load_prepared_spectrum_preserves_zero_padded_object_ids(self):
        prepared = meldz.prepare_jwst_dat_batch(
            ROOT / "examples" / "raw_jwst_dat",
            redshifts=ROOT / "examples" / "raw_jwst_dat" / "redshifts.dat",
        )
        path = ROOT / "outputs" / "test_prepared_roundtrip.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        prepared.to_csv(path, index=False, float_format="%.17g")

        raw_roundtrip = pd.read_csv(path)
        self.assertTrue(np.issubdtype(raw_roundtrip["object_id"].dtype, np.integer))

        loaded = meldz.load_prepared_spectrum(path, "00004")
        expected = prepared.loc[prepared["object_id"] == "00004"].reset_index(drop=True)

        self.assertEqual(loaded["object_id"].unique().tolist(), ["00004"])
        self.assertEqual(len(loaded), 235)
        for col in ["wavelength", "flux", "err", "redshift"]:
            np.testing.assert_array_equal(
                loaded[col].to_numpy(float),
                expected[col].to_numpy(float),
            )


if __name__ == "__main__":
    unittest.main()
