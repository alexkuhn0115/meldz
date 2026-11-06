"""Regression coverage for published PASSAGE cuts and explicit window overrides."""

from pathlib import Path
import sys
import tempfile
import unittest

from astropy.io import fits
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import meldz


class PassageWindowDefaultTests(unittest.TestCase):
    def test_default_reader_uses_published_cuts_with_strict_endpoints(self):
        """Reject the old F115W edge and retain the added F150W upper cell."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Par028_00004.spec1D.fits"
            hdus = [fits.PrimaryHDU()]
            for name, wave in {
                "F115W": [10110., 10130., 10131., 12830.],
                "F150W": [13300., 16705., 16710.],
                "F200W": [17510., 18000., 22400.],
            }.items():
                hdus.append(fits.BinTableHDU.from_columns([
                    fits.Column(name="wave", format="D", array=wave),
                    fits.Column(name="flux", format="D", array=np.ones(len(wave))),
                    fits.Column(name="ferr", format="D", array=np.ones(len(wave))),
                    fits.Column(name="contam", format="D", array=np.zeros(len(wave))),
                    fits.Column(name="npix", format="K", array=np.ones(len(wave), dtype=int)),
                ], name=name))
            fits.HDUList(hdus).writeto(path)
            data = meldz.read_grizli_spec1d(path)
            legacy = meldz.read_grizli_spec1d(path, observed_intervals={
                "F115W": (1.010, 1.283), "F150W": (1.330, 1.670),
                "F200W": (1.751, 2.240),
            })
        np.testing.assert_allclose(data.wavelength, [1.0131, 1.6705, 1.8])
        np.testing.assert_allclose(legacy.wavelength, [1.011, 1.013, 1.0131, 1.8])


if __name__ == "__main__":
    unittest.main()
