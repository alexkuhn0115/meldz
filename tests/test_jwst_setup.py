from fixture_helpers import EXAMPLE_NAMES, load_example_spectrum

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import meldz
from meldz.model import get_active, make_background_basis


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

        self.assertEqual(revision.hyperparams.a4, 3.0)
        self.assertEqual(revision.hyperparams.b4, 3.0)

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

    def test_synthetic_examples_have_full_rank_regional_backgrounds(self):
        for name in EXAMPLE_NAMES:
            with self.subTest(example=name):
                data = load_example_spectrum(name)
                hp = meldz.build_jwst_setup(data).hyperparams
                basis = make_background_basis(
                    hp.lambdas, hp.n_bases, hp.degree,
                    region_labels=hp.background_region_labels,
                    bases_by_region=hp.background_bases_by_region,
                    knots_by_region=hp.background_knots_by_region,
                )
                self.assertEqual(len(hp.lab), 15)
                self.assertEqual(basis.shape, (len(data), 21))
                self.assertEqual(np.linalg.matrix_rank(np.column_stack([np.ones(len(data)), basis])), 22)
                np.testing.assert_array_equal(hp.err, data.err)
                np.testing.assert_array_equal(hp.lambdas, data.wavelength)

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
        prepared = pd.concat([
            load_example_spectrum(name).assign(object_id=f"{index:05d}", redshift=redshift)
            for index, (name, redshift) in enumerate(
                [("synthetic_clear", 1.87), ("synthetic_ambiguous", 1.53)], start=1,
            )
        ], ignore_index=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.csv"
            prepared.to_csv(path, index=False, float_format="%.17g")
            raw_roundtrip = pd.read_csv(path)
            self.assertTrue(np.issubdtype(raw_roundtrip.object_id.dtype, np.integer))
            loaded = meldz.load_prepared_spectrum(path, "00001")

        expected = prepared.loc[prepared.object_id == "00001"].reset_index(drop=True)
        self.assertEqual(loaded.object_id.unique().tolist(), ["00001"])
        self.assertEqual(len(loaded), len(expected))
        for col in ["wavelength", "flux", "err", "redshift"]:
            np.testing.assert_array_equal(loaded[col].to_numpy(float), expected[col].to_numpy(float))

    def test_text_batch_reader_scales_synthetic_data_and_attaches_redshifts(self):
        data = load_example_spectrum()
        raw = pd.DataFrame({
            "wave": data.wavelength * 1e4,
            "flux": data.flux * 1e-20,
            "error": data.err * 1e-20,
        })
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            for object_id in (1, 2):
                raw.to_csv(directory / f"Par028_{object_id:05d}.specG115pG150pG200_1D.dat", index=False)
            redshifts = directory / "redshifts.dat"
            pd.DataFrame({"full_objid": [1, 2], "redshift": [1.87, 1.53]}).to_csv(redshifts, index=False)
            prepared = meldz.prepare_jwst_dat_batch(directory, redshifts=redshifts)

        for object_id, redshift in [("00001", 1.87), ("00002", 1.53)]:
            spectrum = prepared.loc[prepared.object_id == object_id]
            np.testing.assert_allclose(spectrum.wavelength, data.wavelength)
            np.testing.assert_allclose(spectrum.flux, data.flux)
            np.testing.assert_allclose(spectrum.err, data.err)
            np.testing.assert_array_equal(spectrum.redshift, np.full(len(data), redshift))


if __name__ == "__main__":
    unittest.main()
