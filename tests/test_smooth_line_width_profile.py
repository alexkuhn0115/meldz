from dataclasses import replace
import unittest

import numpy as np
import pandas as pd

from meldz.model import _line_width_scales
from meldz.presets import build_jwst_setup


class SmoothLineWidthProfileTests(unittest.TestCase):
    def setUp(self):
        wavelengths = np.linspace(1.03, 2.25, 100)
        data = pd.DataFrame(
            {
                "wavelength": wavelengths,
                "flux": np.zeros_like(wavelengths),
                "err": np.ones_like(wavelengths),
            }
        )
        self.hyperparams = build_jwst_setup(
            data,
            observed_intervals=[(1.03, 2.25)],
        ).hyperparams

    def test_ten_percent_rule_changes_smoothly_across_observed_range(self):
        hyperparams = replace(
            self.hyperparams,
            smooth_line_width_fractional_change=0.10,
        )

        scales = _line_width_scales(
            np.array([1.03, 1.64, 2.25]),
            hyperparams,
        )

        np.testing.assert_allclose(scales, [0.95, 1.00, 1.05], atol=1e-12)

    def test_smooth_and_piecewise_width_rules_cannot_be_combined(self):
        hyperparams = replace(
            self.hyperparams,
            smooth_line_width_fractional_change=0.10,
            blue_to_red_width_ratio=0.9,
        )

        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            _line_width_scales(np.array([1.2]), hyperparams)


if __name__ == "__main__":
    unittest.main()
