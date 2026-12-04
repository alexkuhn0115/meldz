"""Check the runnable synthetic input distributed with the walkthrough."""

from pathlib import Path
import unittest

from astropy.io import fits
import numpy as np

import meldz


EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples/data").glob("*.spec1D.fits"))


class SyntheticExampleTests(unittest.TestCase):
    def test_examples_can_be_read_with_the_public_fits_adapter(self):
        self.assertEqual(len(EXAMPLES), 3)
        for path in EXAMPLES:
            with self.subTest(example=path.name):
                name = path.name.removesuffix(".spec1D.fits")
                spectrum = meldz.read_grizli_spec1d(path, object_id=name)
                self.assertEqual(len(spectrum), 245)
                self.assertEqual(
                    spectrum.groupby("filter", sort=False).size().to_dict(),
                    {"F115W": 60, "F150W": 76, "F200W": 109},
                )
                self.assertTrue(np.isfinite(spectrum[["wavelength", "flux", "err"]]).all().all())
                self.assertTrue((spectrum.err > 0).all())
                self.assertEqual(set(spectrum.object_id), {name})

    def test_bundled_fluxes_are_the_documented_synthetic_realizations(self):
        for path in EXAMPLES:
            with self.subTest(example=path.name), fits.open(path) as hdul:
                self.assertTrue(hdul[0].header["SYNTHET"])
                mean = np.concatenate([hdu.data["model_flux"] for hdu in hdul[1:]])
                error = np.concatenate([hdu.data["ferr"] for hdu in hdul[1:]])
                observed = np.concatenate([hdu.data["flux"] for hdu in hdul[1:]])
                seed = hdul[0].header["SIMSEED"]
                regenerated = mean * 1e20 + np.random.default_rng(seed).normal(size=len(mean)) * error * 1e20
                np.testing.assert_allclose(observed * 1e20, regenerated)
                for hdu in hdul:
                    self.assertNotIn("RA", hdu.header)
                    self.assertNotIn("DEC", hdu.header)
                    self.assertEqual(hdu.verify_checksum(), 1)


if __name__ == "__main__":
    unittest.main()
