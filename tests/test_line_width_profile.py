from dataclasses import replace
import unittest

import numpy as np
import pandas as pd

from meldz.model import compute_phi_matrix
from meldz.presets import build_jwst_setup


def dense_setup():
    wavelengths = np.linspace(0.70, 1.60, 20_001)
    data = pd.DataFrame(
        {
            "wavelength": wavelengths,
            "flux": np.zeros_like(wavelengths),
            "err": np.ones_like(wavelengths),
        }
    )
    setup = build_jwst_setup(
        data,
        observed_intervals=[(0.70, 1.60)],
        line_inventory="candidate_default",
    )
    hyperparams = replace(
        setup.hyperparams,
        eta_fac=np.zeros_like(setup.hyperparams.eta_fac),
        eta_parent_ind=np.zeros_like(setup.hyperparams.eta_parent_ind),
        lab_free_ind=np.arange(1, len(setup.hyperparams.lab) + 1),
        lab_fix_ind=np.array([], dtype=int),
        minimum_ratio_constraints=(),
        ratio_constraints=(),
    )
    return hyperparams


class LineWidthProfileTests(unittest.TestCase):
    def test_ratio_one_exactly_reproduces_existing_profile(self):
        hyperparams = dense_setup()

        baseline = compute_phi_matrix(1.0, 2.0, hyperparams)
        ratio_one = compute_phi_matrix(
            1.0,
            2.0,
            replace(
                hyperparams,
                line_width_transition=1.3,
                blue_to_red_width_ratio=1.0,
            ),
        )

        np.testing.assert_array_equal(ratio_one, baseline)

    def test_ratio_changes_only_lines_blueward_of_transition(self):
        hyperparams = dense_setup()
        baseline = compute_phi_matrix(1.0, 2.0, hyperparams)
        adjusted = compute_phi_matrix(
            1.0,
            2.0,
            replace(
                hyperparams,
                line_width_transition=1.3,
                blue_to_red_width_ratio=0.9,
            ),
        )
        changed = np.array(
            [not np.array_equal(baseline[:, j], adjusted[:, j]) for j in range(baseline.shape[1])]
        )

        self.assertTrue(changed.any())
        self.assertTrue((~changed).any())

    def test_adjusted_gaussian_columns_remain_normalized(self):
        hyperparams = dense_setup()
        adjusted = compute_phi_matrix(
            1.0,
            2.0,
            replace(
                hyperparams,
                line_width_transition=1.3,
                blue_to_red_width_ratio=0.9,
            ),
        )

        areas = np.trapezoid(adjusted, x=hyperparams.lambdas, axis=0)
        np.testing.assert_allclose(areas, 1.0, rtol=2e-3, atol=2e-3)

    def test_width_rule_rejects_invalid_settings(self):
        hyperparams = dense_setup()
        with self.assertRaisesRegex(ValueError, "blue_to_red_width_ratio must be positive"):
            compute_phi_matrix(
                1.0,
                2.0,
                replace(hyperparams, blue_to_red_width_ratio=0.0),
            )
        with self.assertRaisesRegex(ValueError, "line_width_transition is required"):
            compute_phi_matrix(
                1.0,
                2.0,
                replace(hyperparams, blue_to_red_width_ratio=0.9),
            )


if __name__ == "__main__":
    unittest.main()
