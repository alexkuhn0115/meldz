import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from astropy.io import fits


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import meldz


class GrizliSpectrumIOTests(unittest.TestCase):
    def make_fits(self, path):
        def spectrum_hdu(name, wave, flux, ferr, contam, npix, extver=None):
            columns = [
                fits.Column(name="wave", format="D", array=np.asarray(wave, float)),
                fits.Column(name="flux", format="D", array=np.asarray(flux, float)),
                fits.Column(name="ferr", format="D", array=np.asarray(ferr, float)),
                fits.Column(name="contam", format="D", array=np.asarray(contam, float)),
                fits.Column(name="npix", format="K", array=np.asarray(npix, int)),
            ]
            hdu = fits.BinTableHDU.from_columns(columns, name=name)
            if extver is not None:
                hdu.header["EXTVER"] = extver
            return hdu

        primary = fits.PrimaryHDU()
        primary.header["ID"] = 4
        hdus = [
            primary,
            spectrum_hdu(
                "F115W",
                [10090.0, 10140.0, 11000.0, 12820.0, 12840.0],
                [9.0, 2.0, 4.0, 6.0, 9.0],
                [1.0, 0.5, 0.0, 1.5, 1.0],
                [0.0, 0.2, 0.4, 0.6, 0.0],
                [1, 2, 2, 3, 1],
            ),
            spectrum_hdu(
                "F200W",
                [17520.0, 18000.0, 22390.0, 22410.0],
                [5.0, 7.0, np.nan, 9.0],
                [0.4, 0.6, 0.8, 1.0],
                [0.5, 1.0, 0.1, 0.0],
                [2, 0, 2, 2],
            ),
            spectrum_hdu(
                "F115W", [10110.0], [100.0], [1.0], [50.0], [1], extver=290.0
            ),
        ]
        fits.HDUList(hdus).writeto(path)

    def test_reader_uses_combined_hdus_passage_cuts_and_corrected_flux(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "Par028_00004.spec1D.fits"
            self.make_fits(path)

            data = meldz.read_grizli_spec1d(path)

        self.assertEqual(data["filter"].tolist(), ["F115W", "F115W", "F200W"])
        np.testing.assert_allclose(data["wavelength"], [1.014, 1.282, 1.752])
        np.testing.assert_allclose(data["raw_flux"], [2e20, 6e20, 5e20])
        np.testing.assert_allclose(data["contam"], [0.2e20, 0.6e20, 0.5e20])
        np.testing.assert_allclose(data["flux"], [1.8e20, 5.4e20, 4.5e20])
        np.testing.assert_allclose(data["err"], [0.5e20, 1.5e20, 0.4e20])
        self.assertEqual(data["object_id"].unique().tolist(), ["00004"])

    def test_raw_mode_changes_only_response_not_rows_or_errors(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "Par028_00004.spec1D.fits"
            self.make_fits(path)
            corrected = meldz.read_grizli_spec1d(path)
            raw = meldz.read_grizli_spec1d(path, subtract_contam=False)

        self.assertEqual(corrected[["filter", "wavelength"]].to_dict("records"), raw[["filter", "wavelength"]].to_dict("records"))
        np.testing.assert_array_equal(corrected["err"], raw["err"])
        np.testing.assert_array_equal(raw["flux"], raw["raw_flux"])

    def test_filter_intervals_helper_uses_actual_outer_support(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "Par028_00004.spec1D.fits"
            self.make_fits(path)
            data = meldz.read_grizli_spec1d(path)
            data = data.loc[data["filter"] == "F115W"]

        self.assertEqual(
            meldz.observed_intervals_from_filters(data),
            [(1.014, 1.282)],
        )

    def test_filter_intervals_helper_warns_but_does_not_split_at_two_missing_cells(self):
        data = pd.DataFrame(
            {
                "filter": ["F115W"] * 7,
                "wavelength": [1.01, 1.02, 1.03, 1.05, 1.08, 1.09, 1.10],
            }
        )

        with self.assertWarnsRegex(RuntimeWarning, "F115W.*2 expected cells"):
            intervals = meldz.observed_intervals_from_filters(
                data,
                maximum_missing_cells=1,
                filter_intervals={"F115W": (1.0, 1.3)},
            )

        self.assertEqual(intervals, [(1.01, 1.10)])

    def test_filter_intervals_helper_keeps_one_missing_cell_inside_segment(self):
        data = pd.DataFrame(
            {
                "filter": ["F115W"] * 6,
                "wavelength": [1.01, 1.02, 1.03, 1.05, 1.06, 1.07],
            }
        )

        intervals = meldz.observed_intervals_from_filters(
            data,
            maximum_missing_cells=1,
            filter_intervals={"F115W": (1.0, 1.3)},
        )

        self.assertEqual(intervals, [(1.01, 1.07)])

    def test_filter_intervals_helper_warns_without_rejecting_isolated_cell(self):
        data = pd.DataFrame(
            {
                "filter": ["F115W"] * 4,
                "wavelength": [1.01, 1.04, 1.05, 1.06],
            }
        )

        with self.assertWarnsRegex(RuntimeWarning, "F115W.*2 expected cells"):
            intervals = meldz.observed_intervals_from_filters(
                data,
                maximum_missing_cells=1,
                filter_intervals={"F115W": (1.0, 1.3)},
            )

        self.assertEqual(intervals, [(1.01, 1.06)])

    def test_batch_reader_combines_grizli_files_in_object_order(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self.make_fits(root / "Par028_00004.spec1D.fits")
            self.make_fits(root / "Par028_00002.spec1D.fits")

            data = meldz.prepare_grizli_spec1d_batch(root)

        self.assertEqual(data["object_id"].drop_duplicates().tolist(), ["00002", "00004"])
        self.assertEqual(len(data), 6)

    def test_prepare_script_writes_auditable_csv(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self.make_fits(root / "Par028_00004.spec1D.fits")
            output = root / "prepared.csv"
            script = ROOT / "scripts" / "prepare_jwst_fits.py"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--data-dir",
                    str(root),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            prepared = pd.read_csv(output, dtype={"object_id": str})

        self.assertEqual(prepared["object_id"].unique().tolist(), ["00004"])
        np.testing.assert_allclose(prepared["flux"], [1.8e20, 5.4e20, 4.5e20])
        self.assertIn("prepared 1 spectrum", completed.stdout)


if __name__ == "__main__":
    unittest.main()
